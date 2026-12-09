"""Golden runs: ask a configuration a golden question through the Chat pipeline, score its SQL against
the golden SQL and, when the answer step ran, have the judge grade its answer.

In every result record ``model`` is the configuration label (e.g. ``"DeepSeek V4 Pro → Qwen 3.7
Flash"``); ``sql_model`` and ``answer_model`` name the two models behind it.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from evalql.core.context import PipelineContext
from evalql.core.pipeline import StopAfter, answer_question, sql_ran
from evalql.core.pipeline_config import PipelineConfig
from evalql.evals.datasets.schemas import GoldenRecord
from evalql.evals.scorers.answer_judge import judge_answer
from evalql.evals.scorers.components import component_accuracy
from evalql.evals.scorers.exact_match import exact_match
from evalql.evals.scorers.execution import (ResultSet, execution_accuracy, result_diff, result_fingerprint,
                                         result_set_accuracy)
from evalql.evals.scorers.hallucination import schema_hallucinations
from evalql.settings import model_registry

ROWS_KEPT = 20   # rows stored per item; scores are computed on the full (capped) result first

PIPELINE_FIELDS = ("status", "error", "error_stage", "attempts", "first_attempt_sql", "first_attempt_outcome",
                   "retry_used", "blocked_by", "refused", "row_cap_hit", "columns", "answer", "llm_calls",
                   "sql_generation_latency_s", "execution_latency_s", "answer_generation_latency_s",
                   "total_latency_s", "other_latency_s", "total_cost_usd", "stop_after", "timestamp")


def golden_key(record_id: str, config_label: str, repeat: int) -> str:
    return f"golden|{record_id}|{config_label}|{repeat}"


def config_fields(config: PipelineConfig, result: Mapping) -> dict:
    """Who produced a result: the configuration label and the two models (labels and slugs)."""
    return {"model": config.label, "sql_model": config.sql_model, "answer_model": config.answer_model,
            "sql_model_slug": result["sql_model"], "answer_model_slug": result["answer_model"]}


def score_prediction(record: GoldenRecord, golden: ResultSet, result: Mapping,
                     table_columns: Mapping[str, Sequence[str]]) -> dict:
    """Every raw score for one prediction: EX, result-set accuracy, EM, components, hallucination."""
    predicted = ResultSet(result["columns"], result["rows"]) if sql_ran(result) else None
    refused = bool(result.get("refused"))
    ex = execution_accuracy(golden, predicted, order_matters=record.order_matters,
                            answerable=record.answerable, predicted_refused=refused)
    hallucinations = schema_hallucinations(result.get("sql"), table_columns, result.get("error"))
    scores = {
        "ex_strict": ex["ex_strict"],
        "ex_lenient": ex["ex_lenient"],
        "exact_match": exact_match(result.get("sql"), record.golden_sql, table_columns),
        "hallucinations": hallucinations,
        "hallucinated": bool(hallucinations),
        "first_attempt_hallucinated": bool(schema_hallucinations(result.get("first_attempt_sql"), table_columns)),
        "result_fingerprint": result_fingerprint(predicted, record.order_matters),
        "first_attempt_ok": result.get("first_attempt_outcome") == "ok",
        "result_set": None,
        "components": None,
        "result_diff": None,
    }
    if record.answerable:
        usable = None if refused else predicted
        scores["result_set"] = result_set_accuracy(golden, usable, ex["column_assignment"])
        scores["components"] = component_accuracy(result.get("sql"), record.golden_sql, table_columns)
        scores["result_diff"] = result_diff(golden, usable)
    return scores


def judge_if_answered(record: GoldenRecord, golden: ResultSet, result: Mapping, judge_model: str | None) -> dict | None:
    """The judge's verdict on an LLM-written answer; None when no answer was generated
    (the pipeline stopped or failed earlier, or a refusal returned the fixed refusal text)."""
    wrote_answer = any(call.get("step") == "answer_generation" and not call.get("error") for call in result["llm_calls"])
    if judge_model is None or not wrote_answer or result.get("answer") is None:
        return None
    return {"model": judge_model, **judge_answer(record.question, result["answer"], result, golden,
                                                 model_registry()[judge_model])}


def run_correctness_item(run_id: str, record: GoldenRecord, config: PipelineConfig, repeat: int, golden: ResultSet,
                         context: PipelineContext, table_columns: Mapping[str, Sequence[str]],
                         stop_after: StopAfter, judge_model: str | None = None) -> dict:
    """One question x configuration x repeat, through the same pipeline the Chat tab uses."""
    result = answer_question(record.question, config.sql_model_id, answer_model_id=config.answer_model_id,
                             stop_after=stop_after, context=context)
    scores = score_prediction(record, golden, result, table_columns)
    scores["answer_judge"] = judge_if_answered(record, golden, result, judge_model)
    return {
        "key": golden_key(record.id, config.label, repeat), "kind": "golden", "run_id": run_id,
        "item_id": record.id, **config_fields(config, result), "repeat": repeat,
        "question": record.question, "difficulty": record.difficulty, "categories": record.categories,
        "answerable": record.answerable, "order_matters": record.order_matters,
        "paraphrase_of": record.paraphrase_of, "reviewed": record.reviewed,
        "golden_sql": record.golden_sql, "predicted_sql": result["sql"], "executed_sql": result["executed_sql"],
        **{name: result[name] for name in PIPELINE_FIELDS},
        "row_count": len(result["rows"]), "rows_preview": result["rows"][:ROWS_KEPT],
        "scores": scores,
    }
