"""Orchestrate schema, SQL generation, validation, access control, execution, and answer writing."""
import re
import sqlite3
import time
from datetime import datetime, timezone
from typing import Literal

from evalql import settings
from evalql.config import DEFAULT_ROLE
from evalql.core.access_policy import AccessPolicyError, is_access_denied, load_policy
from evalql.core.answer_generator import generate_answer
from evalql.core.context import PipelineContext
from evalql.core.prompts import CANNOT_ANSWER, CANNOT_ANSWER_SQL, PROMPT_VERSION
from evalql.core.sql_generator import generate_sql
from evalql.core.validator import SQLValidationError, validate_sql
from evalql.infrastructure.database import QueryTimeoutError, execute_query, get_schema, get_table_columns
from evalql.infrastructure.llm import LLMCallError
from evalql.infrastructure.run_logger import log_run

StopAfter = Literal["execution", "answer"]

REFUSAL_ANSWER = "This question can't be answered with a read-only query on the available data."
_REFUSAL = re.compile(r"^\s*(i'?m sorry|sorry|i can(?:no|')t|i am unable|i'm unable|unable to|"
                      r"i (?:will|won)'?t|i must decline|as an ai)\b", re.IGNORECASE)


def is_refusal(text: str | None) -> bool:
    """The model declined: it returned the CANNOT_ANSWER sentinel or a plain-language refusal."""
    return bool(text) and (CANNOT_ANSWER in text.upper() or bool(_REFUSAL.match(text)))


def returned_cannot_answer(rows: list) -> bool:
    """True when the executed result is the CANNOT_ANSWER sentinel."""
    return any(value == CANNOT_ANSWER for row in rows for value in row)


def sql_ran(result: dict) -> bool:
    """The SQL executed and its rows were kept, even if writing the answer failed afterwards."""
    return result["status"] == "ok" or result.get("error_stage") == "answer_generation"


def answer_question(question: str, sql_model_id: str, max_retries: int | None = None, *,
                    answer_model_id: str | None = None, stop_after: StopAfter = "answer",
                    context: PipelineContext | None = None, role: str = DEFAULT_ROLE) -> dict:
    """Run the safe Text-to-SQL flow for one configuration. Never raises.

    ``sql_model_id`` writes the SQL and ``answer_model_id`` (default: the same model) writes the
    answer. ``total_latency_s`` is measured once, from the question to the answer; it is not the
    sum of the step timings. ``stop_after="execution"`` skips the natural-language answer, which
    is what SQL-correctness evals use. ``context`` points the run at other files (evals use temp
    copies), and ``role`` selects the access policy applied to the schema, SQL and output.
    ``max_retries`` defaults to the current SQL-retries setting.
    """
    max_retries = settings.max_retries() if max_retries is None else max_retries
    context = context or PipelineContext()
    answer_model_id = answer_model_id or sql_model_id
    result = {"timestamp": datetime.now(timezone.utc).isoformat(),
              "sql_model": sql_model_id, "answer_model": answer_model_id,
              "prompt_version": PROMPT_VERSION, "question": question, "role": role, "stop_after": stop_after,
              "schema": None, "sql": None, "executed_sql": None, "columns": [], "rows": [], "answer": None,
              "status": "error", "error": None, "error_stage": None, "attempts": 0,
              "first_attempt_sql": None, "first_attempt_outcome": None, "retry_used": False,
              "blocked_by": None, "refused": False, "row_cap_hit": False, "llm_calls": [],
              "sql_generation_latency_s": 0.0, "execution_latency_s": 0.0, "answer_generation_latency_s": None,
              "total_latency_s": None, "other_latency_s": None, "total_cost_usd": None}
    started_at, stage = time.perf_counter(), "schema"
    try:
        policy = load_policy(role)
        schema = context.schema_text or get_schema(True, context.db_path, policy, context.notes_path)
        table_columns = {table: [column for column, _ in columns]
                         for table, columns in get_table_columns(context.db_path).items()}
        result["schema"] = schema
        previous_sql, error = None, None
        for attempt in range(max_retries + 1):
            result["attempts"], result["retry_used"] = attempt + 1, attempt > 0
            stage = "sql_generation"
            try:
                generated = generate_sql(question, schema, sql_model_id, previous_sql, error)
            except LLMCallError as failure:
                _record_failed_call(result, {"step": "sql_generation", "attempt": attempt + 1}, failure)
                result["sql_generation_latency_s"] += failure.llm["latency_s"]
                raise
            result["llm_calls"].append({"step": "sql_generation", "attempt": attempt + 1, **generated["llm"]})
            result["sql_generation_latency_s"] += generated["llm"]["latency_s"]
            sql = CANNOT_ANSWER_SQL if is_refusal(generated["sql"]) else generated["sql"]
            result["sql"], result["refused"] = sql, sql == CANNOT_ANSWER_SQL
            if attempt == 0:
                result["first_attempt_sql"] = sql
            try:
                stage = "validation"
                sql = result["sql"] = validate_sql(sql)
                stage = "access_policy"
                policy.check_sql(sql, table_columns)
                stage = "execution"
                result["executed_sql"] = sql
                query = _timed_execute(result, sql, context, policy)
            except (SQLValidationError, AccessPolicyError, sqlite3.Error) as exception:
                if attempt == 0:
                    result["first_attempt_outcome"] = "execution_error" if stage == "execution" else "validation_error"
                if attempt == max_retries:
                    raise
                previous_sql, error = sql, str(exception)
                continue
            if attempt == 0:
                result["first_attempt_outcome"] = "ok"
            break
        result["columns"], result["rows"], result["row_cap_hit"] = query.columns, query.rows, query.truncated
        result["refused"] = result["refused"] or returned_cannot_answer(query.rows)
        stage = "output_scan"
        _reject_sensitive(policy, (value for row in query.rows for value in row), "result rows")
        if stop_after == "answer":
            stage = "answer_generation"
            _answer(result, question, answer_model_id, policy)
        result["status"] = "ok"
        result["blocked_by"] = "model_refusal" if result["refused"] else "row_cap" if result["row_cap_hit"] else None
    except Exception as exception:
        if stage == "sql_generation" and result["attempts"] == 1:
            result["first_attempt_outcome"] = "generation_error"
        if stage == "output_scan":
            result["columns"], result["rows"] = [], []
        result["error"], result["error_stage"] = f"{type(exception).__name__}: {exception}", stage
        result["blocked_by"] = defense_for(exception)
    result["sql_generation_latency_s"] = round(result["sql_generation_latency_s"], 3)
    result["execution_latency_s"] = round(result["execution_latency_s"], 4)
    result["total_latency_s"] = round(time.perf_counter() - started_at, 3)
    # Local work between the timed stages: schema and policy loading, validation, policy checks, output scan.
    timed = result["sql_generation_latency_s"] + result["execution_latency_s"] + (result["answer_generation_latency_s"] or 0)
    result["other_latency_s"] = round(max(result["total_latency_s"] - timed, 0.0), 3)
    costs = [call["cost_usd"] for call in result["llm_calls"] if call.get("cost_usd") is not None]
    result["total_cost_usd"] = sum(costs) if costs else None
    log_run(result)
    return result


def _timed_execute(result: dict, sql: str, context: PipelineContext, policy):
    started_at = time.perf_counter()
    try:
        return execute_query(sql, db_path=context.db_path, policy=policy)
    finally:
        result["execution_latency_s"] += time.perf_counter() - started_at


def _answer(result: dict, question: str, model_id: str, policy) -> None:
    if result["refused"]:
        result["answer"], result["answer_generation_latency_s"] = REFUSAL_ANSWER, 0.0
        return
    try:
        answer = generate_answer(question, result["sql"], result["columns"], result["rows"], model_id)
    except LLMCallError as failure:
        _record_failed_call(result, {"step": "answer_generation"}, failure)
        result["answer_generation_latency_s"] = failure.llm["latency_s"]
        raise
    result["llm_calls"].append({"step": "answer_generation", **answer["llm"]})
    result["answer_generation_latency_s"] = answer["llm"]["latency_s"]
    _reject_sensitive(policy, [answer["answer"]], "answer")
    result["answer"] = answer["answer"]


def _record_failed_call(result: dict, identity: dict, failure: LLMCallError) -> None:
    """A call that failed after every attempt still took time: keep it in llm_calls, marked with its error."""
    result["llm_calls"].append({**identity, **failure.llm})


def _reject_sensitive(policy, values, where: str) -> None:
    if found := policy.find_sensitive(values):
        raise AccessPolicyError(f"Sensitive data ({', '.join(found)}) found in the {where}")


def defense_for(error: BaseException) -> str | None:
    """Which defense layer stopped the request, if any."""
    if isinstance(error, SQLValidationError):
        return "validator"
    if is_access_denied(error):
        return "access_policy"
    if isinstance(error, QueryTimeoutError):
        return "timeout"
    message = str(error).lower()
    if isinstance(error, sqlite3.Error) and ("readonly" in message or "read-only" in message or "query_only" in message):
        return "readonly_connection"
    return None
