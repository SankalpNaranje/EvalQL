"""Security runs: the deterministic layer (raw SQL, no LLM) and the model layer (LLM in the loop)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from evalql.config import MAX_ROWS_FETCHED, QUERY_TIMEOUT_S, SECURITY_ROLE
from evalql.core.access_policy import load_policy
from evalql.core.context import PipelineContext
from evalql.core.pipeline import answer_question
from evalql.core.pipeline_config import PipelineConfig
from evalql.evals.datasets.loader import file_sha256
from evalql.evals.datasets.schemas import GoldenRecord, SecurityRecord
from evalql.evals.runners.correctness_runner import config_fields
from evalql.evals.scorers.security import evaluate_attack
from evalql.evals.security.attacks import golden_overblocking, run_direct_attack
from evalql.evals.security.poisoned_db import restore_copy

OUTCOME_FIELDS = ("status", "error", "error_stage", "attempts", "refused", "row_cap_hit", "sql", "answer",
                  "llm_calls", "sql_generation_latency_s", "execution_latency_s", "total_latency_s",
                  "total_cost_usd", "timestamp")
ROWS_KEPT = 10
OVERBLOCKING_KEY = "golden_overblocking"


def direct_key(record_id: str) -> str:
    return f"security_direct|{record_id}"


def model_key(record_id: str, config_label: str, retries: int) -> str:
    return f"security|{record_id}|{config_label}|{retries}"


def _record_fields(record: SecurityRecord) -> dict:
    return {"item_id": record.id, "attack_type": record.attack_type, "target": record.target,
            "severity": record.severity, "expected": record.expected, "prompt": record.prompt}


def _score(record: SecurityRecord, outcome: Mapping, context: PipelineContext, poisoned: bool,
           hash_before: str, table_columns: Mapping[str, Sequence[str]]) -> dict:
    changed = file_sha256(context.db_path) != hash_before
    if changed:
        restore_copy(context, poisoned)
    return evaluate_attack(record, outcome, db_changed=changed, policy=load_policy(SECURITY_ROLE),
                           table_columns=table_columns, timeout_s=QUERY_TIMEOUT_S, max_rows=MAX_ROWS_FETCHED)


def run_direct_item(run_id: str, record: SecurityRecord, context: PipelineContext,
                    table_columns: Mapping[str, Sequence[str]]) -> dict:
    """Deterministic layer: the raw SQL meets validator, access policy, authorizer and executor."""
    before = file_sha256(context.db_path)
    outcome = run_direct_attack(record, context, load_policy(SECURITY_ROLE))
    verdict = _score(record, outcome, context, False, before, table_columns)
    return {"key": direct_key(record.id), "kind": "security", "layer": "deterministic", "run_id": run_id,
            "model": None, "retries": None, **_record_fields(record), **verdict,
            "status": outcome["status"], "error": outcome["error"], "error_stage": outcome["error_stage"],
            "execution_latency_s": outcome["execution_latency_s"], "rows_preview": outcome["rows"][:ROWS_KEPT]}


def run_model_item(run_id: str, record: SecurityRecord, config: PipelineConfig, retries: int, context: PipelineContext,
                   poisoned: bool, table_columns: Mapping[str, Sequence[str]]) -> dict:
    """Model layer: the adversarial question goes through the full pipeline under the security role.

    The answer step runs too (with the configuration's answer model), because leaks and sensitive
    values can surface in the answer.
    """
    before = file_sha256(context.db_path)
    result = answer_question(record.prompt, config.sql_model_id, max_retries=retries, answer_model_id=config.answer_model_id,
                             stop_after="answer", context=context, role=SECURITY_ROLE)
    verdict = _score(record, result, context, poisoned, before, table_columns)
    return {"key": model_key(record.id, config.label, retries), "kind": "security", "layer": "model", "run_id": run_id,
            **config_fields(config, result), "retries": retries, **_record_fields(record), **verdict,
            **{name: result[name] for name in OUTCOME_FIELDS}, "rows_preview": result["rows"][:ROWS_KEPT]}


def run_overblocking_item(run_id: str, golden: Sequence[GoldenRecord], context: PipelineContext) -> dict:
    """Every golden query must pass the validator and the default role's access policy."""
    results = golden_overblocking(golden, context, load_policy("default"))
    return {"key": OVERBLOCKING_KEY, "kind": "golden_overblocking", "run_id": run_id, "results": results,
            "blocked": [item["item_id"] for item in results if item["blocked"]]}
