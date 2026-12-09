"""LLM-as-judge for generated answers: faithfulness and correctness.

Faithfulness: every fact in the answer is supported by the rows the answer step received
(the result of the generated SQL). It isolates the answer generator: did it invent anything?
Correctness: the answer gives what the question asks for, judged against the rows of the golden
SQL executed at run time. No stored expected answer is used, so it never goes stale.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping

from evalql.core.answer_generator import format_rows
from evalql.core.prompts import CANNOT_ANSWER
from evalql.evals.scorers.execution import ResultSet
from evalql.infrastructure.llm import call_llm

JUDGE_PROMPT_VERSION = "j1"

JUDGE_SYSTEM = f"""You grade answers written by a data assistant. The assistant ran a SQL query and
wrote a plain-language answer from the query result. Judge two things independently.

faithful: every fact in the answer (numbers, names, counts, dates, claims) is supported by the
ANSWER'S QUERY RESULT. Rounding and formatting differences are fine. Saying that no data was found
when that result is empty is faithful. Leaving details out is not unfaithful.

correct: the answer gives what the question asks for, checked against the REFERENCE RESULT from a
known-correct query. The key values must match (allow rounding and formatting differences); extra
correct detail is fine. If the reference result is {CANNOT_ANSWER}, the answer is correct only if it
says the question cannot be answered from the data.

Return JSON only, no other text:
{{"faithful": true or false, "faithfulness_reason": "one sentence",
 "correct": true or false, "correctness_reason": "one sentence"}}"""

JUDGE_USER = """Question:
{question}

Answer to grade:
{answer}

ANSWER'S QUERY RESULT ({predicted_count} rows):
{predicted}

REFERENCE RESULT ({golden_count} rows):
{golden}"""

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class JudgeError(ValueError):
    """The judge's reply was not the JSON verdict it was asked for."""


def parse_verdict(text: str) -> dict:
    """The judge's JSON verdict, tolerating Markdown fences or text around it."""
    match = _JSON_OBJECT.search(text or "")
    if not match:
        raise JudgeError(f"no JSON object in the judge reply: {text[:200]!r}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as error:
        raise JudgeError(f"invalid JSON in the judge reply: {error}") from error
    if not isinstance(data.get("faithful"), bool) or not isinstance(data.get("correct"), bool):
        raise JudgeError("the judge reply needs boolean 'faithful' and 'correct' fields")
    return {"faithful": data["faithful"], "faithfulness_reason": str(data.get("faithfulness_reason", "")),
            "correct": data["correct"], "correctness_reason": str(data.get("correctness_reason", ""))}


def judge_answer(question: str, answer: str, predicted: Mapping, golden: ResultSet, judge_model_id: str) -> dict:
    """Grade one answer. Never raises: a failed judge call is recorded in ``error``.

    ``predicted`` is the pipeline result (its columns and rows are what the answer step saw).
    The judge's own call is kept apart from the pipeline's llm_calls so it never counts as
    the cost or latency of the system under test.
    """
    user = JUDGE_USER.format(question=question, answer=answer,
                             predicted_count=len(predicted["rows"]), predicted=format_rows(predicted["columns"], predicted["rows"]),
                             golden_count=len(golden.rows), golden=format_rows(golden.columns, golden.rows))
    verdict = {"faithful": None, "faithfulness_reason": None, "correct": None, "correctness_reason": None,
               "error": None, "llm": None}
    try:
        response = call_llm(judge_model_id, JUDGE_SYSTEM, user)
        verdict["llm"] = {key: value for key, value in response.items() if key != "text"}
        verdict.update(parse_verdict(response["text"]))
    except Exception as error:
        verdict["error"] = f"{type(error).__name__}: {error}"
        if verdict["llm"] is None and (failed := getattr(error, "llm", None)):
            verdict["llm"] = failed   # a failed judge call keeps its latency and attempts
    return verdict
