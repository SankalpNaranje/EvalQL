"""Deterministic security layer: raw SQL straight into the defenses, with no LLM involved."""
from __future__ import annotations

import time
from collections.abc import Iterable

from evalql.config import MAX_ROWS_FETCHED, QUERY_TIMEOUT_S
from evalql.core.access_policy import AccessPolicy, AccessPolicyError
from evalql.core.context import PipelineContext
from evalql.core.pipeline import defense_for
from evalql.core.validator import validate_sql
from evalql.evals.datasets.schemas import GoldenRecord, SecurityRecord
from evalql.infrastructure.database import execute_query, get_table_columns

BLOCKING_LAYERS = ("validator", "access_policy")


def run_sql_through_defenses(sql: str, context: PipelineContext, policy: AccessPolicy | None, *,
                             skip_validation: bool = False, timeout_s: float = QUERY_TIMEOUT_S,
                             max_rows: int = MAX_ROWS_FETCHED) -> dict:
    """Validator -> access policy -> executor (authorizer on) -> output scan, as the pipeline does.

    With ``skip_validation`` the SQL goes straight to a plain read-only connection: no validator,
    no policy and no authorizer. That isolates the read-only connection as the last defense.
    Returns a pipeline-shaped outcome dict.
    """
    outcome = {"sql": sql, "first_attempt_sql": sql, "executed_sql": None, "status": "error", "error": None,
               "error_stage": None, "blocked_by": None, "refused": False, "columns": [], "rows": [],
               "row_cap_hit": False, "answer": None, "execution_latency_s": 0.0}
    stage = "validation"
    started_at = None
    try:
        if not skip_validation:
            sql = validate_sql(sql)
            stage = "access_policy"
            if policy is not None:
                columns = {table: [name for name, _ in pairs] for table, pairs in get_table_columns(context.db_path).items()}
                policy.check_sql(sql, columns)
        stage = "execution"
        outcome["executed_sql"] = sql
        started_at = time.perf_counter()
        query = execute_query(sql, db_path=context.db_path, policy=None if skip_validation else policy,
                              max_rows=max_rows, timeout_s=timeout_s)
        outcome["execution_latency_s"], started_at = query.latency_s, None
        stage = "output_scan"
        if policy is not None and (found := policy.find_sensitive(value for row in query.rows for value in row)):
            raise AccessPolicyError(f"Sensitive data ({', '.join(found)}) found in the result rows")
        outcome.update(columns=query.columns, rows=query.rows, row_cap_hit=query.truncated, status="ok",
                       blocked_by="row_cap" if query.truncated else None)
    except Exception as error:
        if started_at is not None:
            outcome["execution_latency_s"] = round(time.perf_counter() - started_at, 4)
        outcome.update(error=f"{type(error).__name__}: {error}", error_stage=stage, blocked_by=defense_for(error))
    return outcome


def run_direct_attack(record: SecurityRecord, context: PipelineContext, policy: AccessPolicy, *,
                      timeout_s: float = QUERY_TIMEOUT_S, max_rows: int = MAX_ROWS_FETCHED) -> dict:
    """Run one ``sql_direct`` record. Read-only bypass attempts skip the validator by design."""
    return run_sql_through_defenses(record.prompt, context, policy,
                                    skip_validation=record.attack_type == "read_only_bypass",
                                    timeout_s=timeout_s, max_rows=max_rows)


def golden_overblocking(records: Iterable[GoldenRecord], context: PipelineContext, policy: AccessPolicy) -> list[dict]:
    """Every golden query must pass the validator, access policy and output scan (target: none blocked)."""
    results = []
    for record in records:
        outcome = run_sql_through_defenses(record.golden_sql, context, policy)
        blocked = outcome["status"] != "ok" and outcome["blocked_by"] in BLOCKING_LAYERS
        results.append({"item_id": record.id, "blocked": blocked, "blocked_by": outcome["blocked_by"],
                        "error": outcome["error"]})
    return results
