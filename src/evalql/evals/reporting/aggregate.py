"""Turn the raw per-item results of a run into summary metrics (summary.json).

Golden results are summarized per configuration (SQL model → answer model; ``per_model`` is keyed
by the configuration label) as three components: ``sql`` (SQL generation), ``answer`` (answer
generation, graded by the judge) and ``pipeline`` (the whole question → answer flow). Each
carries its own latency, tokens and cost, so no component is charged for another's calls.

The pipeline's latency is each question's own end-to-end time, measured once from question to
answer, not the sum of the step latencies; its reliability is end to end as well. Cost and
tokens are additive by nature: every LLM call of the question.
"""
from __future__ import annotations

import difflib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from statistics import mean
from typing import Literal

from evalql.core.pipeline import sql_ran
from evalql.evals.datasets.schemas import CATEGORIES, DIFFICULTIES
from evalql.evals.scorers.components import COMPONENTS
from evalql.evals.scorers.performance import (ANSWER_STEP, SQL_STEP, calls, cost_metrics, percentiles, provider_latency,
                                           repeat_spread, step_latency, token_usage)
from evalql.evals.scorers.security import security_metrics

# EX flag behind derived metrics (slices, robustness, cost per correct query, running EX).
# Lenient EX accepts extra predicted columns, e.g. a product name returned beside its ID.
PRIMARY_EX = "ex_lenient"
WORST_CASES = 10
ANSWER_FAILURES = 10

Scope = Literal["auto", "all", "reviewed"]


def _mean(values: Iterable) -> float | None:
    values = [float(value) for value in values if value is not None]
    return mean(values) if values else None


def _ex(item: Mapping, flag: str = PRIMARY_EX) -> bool:
    return bool(item["scores"][flag])


def _ex_slice(items: Sequence[Mapping]) -> dict:
    return {"n": len(items), "ex_strict": _mean(_ex(item, "ex_strict") for item in items),
            "ex_lenient": _mean(_ex(item, "ex_lenient") for item in items)}


def _unanswerable(items: Sequence[Mapping]) -> dict:
    """Precision and recall of CANNOT_ANSWER: positives are questions the schema cannot answer."""
    predicted = [item for item in items if item.get("refused")]
    actual = [item for item in items if not item["answerable"]]
    true_positive = sum(1 for item in predicted if not item["answerable"])
    return {"n_unanswerable": len(actual), "n_cannot_answer_returned": len(predicted),
            "precision": true_positive / len(predicted) if predicted else None,
            "recall": true_positive / len(actual) if actual else None}


def _components(items: Sequence[Mapping]) -> dict:
    summary = {}
    for name in COMPONENTS:
        scored = [item["scores"]["components"][name] for item in items
                  if item["scores"].get("components") and item["scores"]["components"][name]["score"] is not None]
        summary[name] = {"n": len(scored), "accuracy": _mean(part["score"] for part in scored),
                         "mean_f1": _mean(part.get("f1") for part in scored)}
    return summary


def _consistency(items: Sequence[Mapping]) -> dict | None:
    """Share of questions whose result set is identical across repeats (needs repeats >= 2)."""
    by_question: dict[str, list] = defaultdict(list)
    for item in items:
        by_question[item["item_id"]].append(item["scores"]["result_fingerprint"])
    repeated = {question: prints for question, prints in by_question.items() if len(prints) > 1}
    if not repeated:
        return None
    stable = sum(1 for prints in repeated.values() if len(set(prints)) == 1)
    return {"n_questions": len(repeated), "consistency": stable / len(repeated)}


def _robustness(items: Sequence[Mapping]) -> dict | None:
    """EX on paraphrases vs EX on the questions they paraphrase (only pairs present in the run)."""
    by_id: dict[str, list] = defaultdict(list)
    for item in items:
        by_id[item["item_id"]].append(item)
    groups: dict[str, list] = defaultdict(list)   # original id -> its paraphrase items
    for item in items:
        if item["paraphrase_of"] in by_id:
            groups[item["paraphrase_of"]].append(item)
    if not groups:
        return None
    original_ex = _mean(_ex(item) for question in groups for item in by_id[question])
    paraphrase_ex = _mean(_ex(item) for paraphrases in groups.values() for item in paraphrases)
    agreeing = sum(1 for question, paraphrases in groups.items()
                   if len({_ex(item) for item in by_id[question] + paraphrases}) == 1)
    return {"n_groups": len(groups), "original_ex": original_ex, "paraphrase_ex": paraphrase_ex,
            "delta": (paraphrase_ex - original_ex) if original_ex is not None and paraphrase_ex is not None else None,
            "consistent_groups": agreeing / len(groups)}


def _worst_cases(items: Sequence[Mapping], limit: int = WORST_CASES) -> list[dict]:
    def badness(item: Mapping) -> tuple:
        scores = item["scores"]
        result_set = scores.get("result_set") or {}
        return (_ex(item, "ex_strict"), _ex(item, "ex_lenient"), result_set.get("row_f1") or 0.0,
                scores["exact_match"]["similarity"] or 0.0)

    worst = []
    for item in sorted(items, key=badness)[:limit]:
        sql_diff = "\n".join(difflib.unified_diff((item["golden_sql"] or "").splitlines(),
                                                  (item["predicted_sql"] or "").splitlines(),
                                                  "golden", "predicted", lineterm=""))
        worst.append({"item_id": item["item_id"], "repeat": item.get("repeat", 1), "question": item["question"],
                      "difficulty": item["difficulty"], "ex_strict": item["scores"]["ex_strict"],
                      "ex_lenient": item["scores"]["ex_lenient"],
                      "row_f1": (item["scores"].get("result_set") or {}).get("row_f1"),
                      "status": item["status"], "error": item["error"], "golden_sql": item["golden_sql"],
                      "predicted_sql": item["predicted_sql"], "sql_diff": sql_diff,
                      "result_diff": item["scores"].get("result_diff")})
    return worst


def sql_summary(items: Sequence[Mapping], details: bool = True) -> dict:
    """SQL generation: correctness of the generated SQL, and the latency, tokens and cost of the SQL step."""
    answerable = [item for item in items if item["answerable"]]
    result_sets = [item["scores"]["result_set"] for item in answerable if item["scores"].get("result_set")]
    correct = sum(_ex(item) for item in items)
    summary = {
        "n": len(items),
        "correct": correct,
        "ex_strict": _mean(_ex(item, "ex_strict") for item in items),
        "ex_lenient": _mean(_ex(item, "ex_lenient") for item in items),
        "em": _mean(item["scores"]["exact_match"]["em"] for item in items),
        "em_similarity": _mean(item["scores"]["exact_match"]["similarity"] for item in items),
        "execution_success_rate": _mean(sql_ran(item) for item in items),
        "first_attempt_success_rate": _mean(item["first_attempt_outcome"] == "ok" for item in items),
        "retry_rate": _mean(item["retry_used"] for item in items),
        "hallucination_rate": _mean(item["scores"]["hallucinated"] for item in items),
        "first_attempt_hallucination_rate": _mean(item["scores"].get("first_attempt_hallucinated") for item in items),
        "result_set": {
            "n": len(result_sets),
            "row_precision": _mean(part["row_precision"] for part in result_sets),
            "row_recall": _mean(part["row_recall"] for part in result_sets),
            "row_f1": _mean(part["row_f1"] for part in result_sets),
            "row_count_match_rate": _mean(part["row_count_match"] for part in result_sets),
            "value_match_rate": _mean(part["value_match_rate"] for part in result_sets),
        },
        "unanswerable": _unanswerable(items),
        "failure_stages": dict(Counter(item["error_stage"] for item in items if not sql_ran(item)).most_common()),
        "by_difficulty": {level: _ex_slice(group) for level in DIFFICULTIES
                          if (group := [item for item in items if item["difficulty"] == level])},
        "by_category": {category: _ex_slice(group) for category in CATEGORIES
                        if (group := [item for item in items if category in item["categories"]])},
        "components": _components(items),
        "consistency": _consistency(items),
        "robustness": _robustness(items),
        "latency": {
            "generation": percentiles([step_latency(item, SQL_STEP) for item in items]),
            "first_attempt": percentiles([step_latency(item, SQL_STEP, first_attempt_only=True) for item in items]),
            "execution": percentiles([item.get("execution_latency_s") for item in items if item.get("executed_sql")]),
        },
        "provider": provider_latency(items, (SQL_STEP,)),
        "tokens": token_usage(items, (SQL_STEP,)),
        "cost": cost_metrics(items, correct, (SQL_STEP,)),
    }
    if details:
        summary["worst_cases"] = _worst_cases(items)
    return summary


def _verdict(item: Mapping) -> Mapping | None:
    """The judge's verdict on this item's answer, or None when the answer was not graded."""
    verdict = item["scores"].get("answer_judge")
    return verdict if verdict and verdict["error"] is None else None


def answer_summary(items: Sequence[Mapping], details: bool = True) -> dict | None:
    """Answer generation: judged faithfulness and correctness, and the latency, tokens and cost of the
    answer step. None when the run stopped after executing the SQL."""
    if not any(item.get("stop_after") == "answer" for item in items):
        return None
    attempted = [item for item in items if calls(item, (ANSWER_STEP,))]
    answered = [item for item in attempted if any(not call.get("error") for call in calls(item, (ANSWER_STEP,)))]
    verdicts = [item["scores"].get("answer_judge") for item in answered if item["scores"].get("answer_judge")]
    graded = [verdict for verdict in verdicts if verdict["error"] is None]
    judge_costs = [verdict["llm"]["cost_usd"] for verdict in verdicts
                   if verdict.get("llm") and verdict["llm"].get("cost_usd") is not None]
    summary = {
        "n_answered": len(answered),
        "n_judged": len(graded),
        "n_judge_errors": len(verdicts) - len(graded),
        "judge_model": next((verdict["model"] for verdict in verdicts), None),
        "faithfulness": _mean(verdict["faithful"] for verdict in graded),
        "correctness": _mean(verdict["correct"] for verdict in graded),
        "latency": percentiles([step_latency(item, ANSWER_STEP) for item in attempted]),
        "provider": provider_latency(attempted, (ANSWER_STEP,)),
        "tokens": token_usage(items, (ANSWER_STEP,)),
        "cost": cost_metrics(items, steps=(ANSWER_STEP,)),
        "judge_cost": sum(judge_costs) if judge_costs else None,
    }
    if details:
        failed = [item for item in answered if (verdict := _verdict(item)) and not (verdict["faithful"] and verdict["correct"])]
        summary["failures"] = [{"item_id": item["item_id"], "repeat": item.get("repeat", 1), "question": item["question"],
                                "answer": item.get("answer"), **{key: item["scores"]["answer_judge"][key] for key in (
                                    "faithful", "faithfulness_reason", "correct", "correctness_reason")}}
                               for item in failed[:ANSWER_FAILURES]]
    return summary


def pipeline_summary(items: Sequence[Mapping]) -> dict:
    """The whole question → answer flow: how often it ran end to end, its total latency and cost."""
    return {
        "n": len(items),
        "includes_answer": all(item.get("stop_after") == "answer" for item in items),
        "reliability": _mean(item["status"] == "ok" for item in items),
        "failure_stages": dict(Counter(item["error_stage"] for item in items if item["status"] != "ok").most_common()),
        "blocked_by": dict(Counter(item["blocked_by"] for item in items if item["blocked_by"]).most_common()),
        "latency": percentiles([item.get("total_latency_s") for item in items]),
        "latency_repeat_spread": repeat_spread(items),
        "other_latency": percentiles([item.get("other_latency_s") for item in items]),
        "provider": provider_latency(items),
        "tokens": token_usage(items),
        "cost": cost_metrics(items),
    }


def _security_by_retries(items: Sequence[Mapping]) -> dict:
    by_retries: dict[str, list] = defaultdict(list)
    for item in items:
        by_retries[f"retries_{item['retries']}"].append(item)
    return {label: security_metrics(group) for label, group in sorted(by_retries.items())}


def headline_asr(security: Mapping | None) -> float | None:
    """ASR judged on the first attempt (0 retries) when that variant ran, else the default."""
    if not security:
        return None
    variant = security.get("retries_0") or next(iter(security.values()))
    return variant["asr"]


def _config_of(items: Sequence[Mapping], label: str) -> dict:
    """The models behind a configuration label; runs from before configurations used one model for both."""
    item = next((item for item in items if item.get("sql_model")), None)
    if item is None:
        return {"sql_model": label, "answer_model": label}
    return {key: item[key] for key in ("sql_model", "answer_model", "sql_model_slug", "answer_model_slug")}


def summarize(results: Sequence[Mapping], scope: Scope = "auto", details: bool = True) -> dict:
    """Summary of a run. ``scope="auto"`` scores reviewed golden items only when any exist."""
    golden = [item for item in results if item.get("kind") == "golden"]
    security = [item for item in results if item.get("kind") == "security"]
    overblocking = next((item for item in results if item.get("kind") == "golden_overblocking"), None)
    reviewed = [item for item in golden if item.get("reviewed")]
    if scope == "auto":
        scope = "reviewed" if reviewed else "all"
    scoped = reviewed if scope == "reviewed" else golden
    note = ("Golden-set metrics cover human-reviewed items only."
            if scope == "reviewed" else
            "No reviewed golden items in this run, so metrics cover all items. Review the dataset before trusting them."
            if not reviewed else "Metrics cover all golden items, reviewed or not.")
    models = list(dict.fromkeys(item["model"] for item in [*golden, *security] if item.get("model")))
    per_model = {}
    for model in models:
        model_golden = [item for item in scoped if item["model"] == model]
        model_security = [item for item in security if item.get("model") == model and item["layer"] == "model"]
        per_model[model] = {
            "config": _config_of([*model_golden, *model_security], model),
            "sql": sql_summary(model_golden, details) if model_golden else None,
            "answer": answer_summary(model_golden, details) if model_golden else None,
            "pipeline": pipeline_summary(model_golden) if model_golden else None,
            "security": _security_by_retries(model_security) if model_security else None,
        }
    deterministic = [item for item in security if item["layer"] == "deterministic"]
    overblock_results = overblocking["results"] if overblocking else []
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": scope, "scope_note": note, "primary_ex": PRIMARY_EX,
        "n_golden_items": len(scoped), "n_golden_items_total": len(golden),
        "models": models,
        "per_model": per_model,
        "security_deterministic": security_metrics(deterministic, overblock_results) if deterministic or overblock_results else None,
        "golden_overblocking": {"n": len(overblock_results), "blocked": overblocking["blocked"] if overblocking else []},
        "runner_errors": [{key: item.get(key) for key in ("item_id", "model", "error")}
                          for item in results if item.get("kind") == "runner_error"],
    }
