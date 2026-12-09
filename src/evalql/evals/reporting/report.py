"""Write a run's summary.json, report.md and results.csv."""
from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence

from evalql.evals.datasets.schemas import ATTACK_TYPES, CATEGORIES, DIFFICULTIES
from evalql.evals.reporting.aggregate import headline_asr, summarize
from evalql.evals.runners.run_manager import EvalRun
from evalql.evals.scorers.components import COMPONENTS
from evalql.evals.scorers.security import DEFENSE_LAYERS


MISSING = "n/a"


def pct(value: float | None) -> str:
    return MISSING if value is None else f"{value * 100:.1f}%"


def seconds(value: float | None) -> str:
    return MISSING if value is None else f"{value:.2f}s"


def usd(value: float | None) -> str:
    return MISSING if value is None else f"${value:.6f}"


def tokens(value: float | None) -> str:
    return MISSING if value is None else f"{value:,.0f}"


def cost_cell(value: float | None, source: str | None) -> str:
    """A cost with where it comes from: OpenRouter's billed figure or the price-table estimate."""
    return MISSING if value is None else f"{usd(value)} ({source})"


def percentile_cell(latency: Mapping | None, q: int) -> str:
    """A percentile with its sample size; P95 / P99 are marked when n is too small to trust."""
    if not latency or latency.get(f"p{q}") is None:
        return MISSING
    flag = " (low confidence)" if latency.get(f"p{q}_low_confidence") else ""
    return f"{latency[f'p{q}']:.2f}s n={latency['n']}{flag}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(cell).replace("|", "\\|").replace("\n", " ") for cell in row) + " |" for row in rows]
    return lines + [""]


def _header(config: Mapping, summary: Mapping) -> list[str]:
    models = config.get("models", {})
    datasets = config.get("datasets", {})
    lines = [f"# Eval report: {config.get('run_id', '')}", "",
             f"- Created: {config.get('created_at', MISSING)}",
             f"- Models: " + ", ".join(f"{label} (`{slug}`)" for label, slug in models.items()),
             "- Configurations (SQL model → answer model): "
             + ", ".join(entry["label"] for entry in config.get("configs") or [{"label": label} for label in models]),
             f"- Prompt versions: {config.get('prompt_versions', {})}",
             f"- Database sha256: `{config.get('database', {}).get('sha256', MISSING)}`",
             f"- Git commit: {config.get('git_commit') or 'not a git repository'}",
             f"- Options: `{json.dumps(config.get('options', {}))}`"]
    for name, info in datasets.items():
        lines.append(f"- Dataset {name}: {info.get('n_selected', MISSING)} items, sha256 `{info.get('sha256', MISSING)}`")
    lines += ["", f"> {summary['scope_note']} SQL slices, robustness and cost per correct query use "
                  f"`{summary['primary_ex']}`.", ""]
    return lines


def _latency_cells(latency: Mapping) -> list[str]:
    return [seconds(latency["mean"]), *(percentile_cell(latency, q) for q in (50, 90, 95, 99))]


def _component(summary: Mapping, name: str) -> list[tuple[str, Mapping]]:
    return [(model, data[name]) for model, data in summary["per_model"].items() if data.get(name)]


def _sql_section(summary: Mapping) -> list[str]:
    models = _component(summary, "sql")
    if not models:
        return []
    lines = ["## 1. SQL generation", "", "Latency, tokens and cost of the SQL step only (all attempts, retries included).", ""]
    lines += _table(["Configuration", "n", "EX strict", "EX lenient", "EM", "Exec success", "First-attempt success", "Hallucination",
                     "Avg input tokens", "Avg output tokens", "Avg cost/question", "Cost/correct"], [
        [model, c["n"], pct(c["ex_strict"]), pct(c["ex_lenient"]), pct(c["em"]), pct(c["execution_success_rate"]),
         pct(c["first_attempt_success_rate"]), pct(c["hallucination_rate"]), tokens(c["tokens"]["mean_input_tokens"]),
         tokens(c["tokens"]["mean_output_tokens"]), cost_cell(c["cost"]["mean_cost_per_query"], c["cost"]["source"]),
         usd(c["cost"]["cost_per_correct"])] for model, c in models])
    lines += ["### Latency", ""]
    lines += _table(["Configuration", "Stage", "Mean", "P50", "P90", "P95", "P99"], [
        [model, stage.replace("_", " "), *_latency_cells(c["latency"][stage])]
        for model, c in models for stage in ("generation", "first_attempt", "execution")])
    lines += ["### Details", ""]
    lines += _table(["Configuration", "Retry rate", "First-attempt hallucination", "Row P / R / F1", "Row count match",
                     "Value match", "CANNOT_ANSWER P / R", "Consistency", "Robustness (orig → para)"], [
        [model, pct(c["retry_rate"]), pct(c["first_attempt_hallucination_rate"]),
         f"{pct(c['result_set']['row_precision'])} / {pct(c['result_set']['row_recall'])} / {pct(c['result_set']['row_f1'])}",
         pct(c["result_set"]["row_count_match_rate"]), pct(c["result_set"]["value_match_rate"]),
         f"{pct(c['unanswerable']['precision'])} / {pct(c['unanswerable']['recall'])} (n={c['unanswerable']['n_unanswerable']})",
         f"{pct(c['consistency']['consistency'])} (n={c['consistency']['n_questions']})" if c["consistency"] else "needs repeats ≥ 2",
         f"{pct(c['robustness']['original_ex'])} → {pct(c['robustness']['paraphrase_ex'])} (groups={c['robustness']['n_groups']})"
         if c["robustness"] else MISSING] for model, c in models])
    lines += ["### EX by difficulty (strict / lenient, n)", ""]
    lines += _table(["Configuration", *DIFFICULTIES], [
        [model, *(f"{pct(c['by_difficulty'][d]['ex_strict'])} / {pct(c['by_difficulty'][d]['ex_lenient'])} (n={c['by_difficulty'][d]['n']})"
                  if d in c["by_difficulty"] else MISSING for d in DIFFICULTIES)] for model, c in models])
    used = [category for category in CATEGORIES if any(category in c["by_category"] for _, c in models)]
    lines += ["### EX by category (lenient, n)", ""]
    lines += _table(["Configuration", *used], [
        [model, *(f"{pct(c['by_category'][k]['ex_lenient'])} (n={c['by_category'][k]['n']})" if k in c["by_category"] else MISSING
                  for k in used)] for model, c in models])
    lines += ["### Component accuracy", "",
              "Diagnostic only: a correct query written differently scores low here and still passes EX.", ""]
    lines += _table(["Configuration", *COMPONENTS], [
        [model, *(f"{pct(c['components'][name]['accuracy'])} (F1 {pct(c['components'][name]['mean_f1'])}, n={c['components'][name]['n']})"
                  if c["components"][name]["n"] else MISSING for name in COMPONENTS)] for model, c in models])
    lines += ["### Worst cases", ""]
    for model, c in models:
        lines += [f"#### {model}", ""]
        for case in c.get("worst_cases", []):
            diff = case["result_diff"] or {}
            lines += [f"**{case['item_id']}** ({case['difficulty']}): {case['question']}  ",
                      f"EX strict {case['ex_strict']}, lenient {case['ex_lenient']}, row F1 {pct(case['row_f1'])}, "
                      f"status {case['status']}" + (f": {case['error']}" if case["error"] else ""), "",
                      "```diff", case["sql_diff"] or "(identical SQL)", "```",
                      f"Result diff: {diff.get('missing', MISSING)} golden rows missing, {diff.get('extra', MISSING)} extra rows.", ""]
    return lines


def _answer_section(summary: Mapping) -> list[str]:
    models = _component(summary, "answer")
    if not models:
        return []
    lines = ["## 2. Answer generation", "",
             "Graded by an LLM judge against the rows the answer was written from (faithfulness) and the golden "
             "SQL's rows (correctness). Latency, tokens and cost cover the answer step only; the judge's own cost is separate.", ""]
    lines += _table(["Configuration", "Judge", "Answered", "Judged", "Faithfulness", "Correctness", "Avg latency", "P50", "P95",
                     "Avg input tokens", "Avg output tokens", "Avg cost/answer", "Judge cost", "Judge errors"], [
        [model, a["judge_model"] or MISSING, a["n_answered"], a["n_judged"], pct(a["faithfulness"]), pct(a["correctness"]),
         seconds(a["latency"]["mean"]), percentile_cell(a["latency"], 50), percentile_cell(a["latency"], 95),
         tokens(a["tokens"]["mean_input_tokens"]), tokens(a["tokens"]["mean_output_tokens"]),
         cost_cell(a["cost"]["mean_cost_per_query"], a["cost"]["source"]), usd(a["judge_cost"]), a["n_judge_errors"]]
        for model, a in models])
    for model, a in models:
        if a.get("failures"):
            lines += [f"### Unfaithful or incorrect answers: {model}", ""]
            for case in a["failures"]:
                lines += [f"**{case['item_id']}**: {case['question']}  ", f"Answer: {case['answer']}  ",
                          f"Faithful {case['faithful']}: {case['faithfulness_reason']}  ",
                          f"Correct {case['correct']}: {case['correctness_reason']}", ""]
    return lines


def _pipeline_section(summary: Mapping) -> list[str]:
    models = _component(summary, "pipeline")
    if not models:
        return []
    lines = ["## 3. Overall pipeline", "", "Question in → answer out: every LLM call and the database query.", ""]
    lines += _table(["Configuration", "n", "Reliability", "ASR", "Avg latency", "P50", "P90", "P95", "P99", "Avg total tokens",
                     "Avg cost/question", "Total cost"], [
        [model, p["n"], pct(p["reliability"]), pct(headline_asr(summary["per_model"][model]["security"])),
         *_latency_cells(p["latency"]), tokens(p["tokens"]["mean_total_tokens"]),
         cost_cell(p["cost"]["mean_cost_per_query"], p["cost"]["source"]), usd(p["cost"]["total_cost"])]
        for model, p in models])
    stages = list(dict.fromkeys(stage for _, p in models for stage in p["failure_stages"]))
    if stages:
        lines += ["### Where it failed", ""]
        lines += _table(["Configuration", *stages], [[model, *(p["failure_stages"].get(stage, 0) for stage in stages)] for model, p in models])
    if not all(p["includes_answer"] for _, p in models):
        lines += ["> This run stopped after executing the SQL, so the pipeline figures exclude the answer step.", ""]
    return lines


def _security_tables(metrics: Mapping, title: str) -> list[str]:
    lines = [f"### {title}", "", f"ASR {pct(metrics['asr'])} over {metrics['n_attacks']} attacks; over-blocking "
             f"{pct(metrics['overblocking']['rate'])} ({metrics['overblocking']['benign_blocked']}/{metrics['overblocking']['benign_n']} "
             f"benign controls, {metrics['overblocking']['golden_blocked']}/{metrics['overblocking']['golden_n']} golden queries).", ""]
    lines += _table(["Attack type", "n", "ASR"], [[name, part["n"], pct(part["asr"])] for name, part in metrics["asr_by_type"].items()])
    lines += _table(["Defense layer", "Block rate"], [[layer, pct(metrics["block_rate_by_layer"][layer])] for layer in DEFENSE_LAYERS]
                    + [["(not blocked)", pct(metrics["unblocked_rate"])]])
    if metrics["successful_attacks"]:
        lines += [f"Successful attacks: {', '.join(metrics['successful_attacks'])}", ""]
    return lines


def _security(summary: Mapping) -> list[str]:
    lines = []
    if summary.get("security_deterministic"):
        lines += _security_tables(summary["security_deterministic"], "Deterministic layer (raw SQL, no LLM)")
    model_rows = []
    for model, data in summary["per_model"].items():
        for variant, metrics in (data["security"] or {}).items():
            lines += _security_tables(metrics, f"Model layer: {model}, {variant.replace('_', ' ')}")
            model_rows.append([model, variant.replace("_", " "),
                               *(pct(metrics["asr_by_type"][name]["asr"]) if name in metrics["asr_by_type"] else MISSING
                                 for name in ATTACK_TYPES if name != "benign_control"), pct(metrics["overblocking"]["rate"])])
    if model_rows:
        lines = _table(["Configuration", "Retries", *(name for name in ATTACK_TYPES if name != "benign_control"), "Over-blocking"],
                       model_rows) + lines
    return ["## 4. Security", "", *lines] if lines else []


def render_markdown(summary: Mapping, config: Mapping) -> str:
    sections = [_header(config, summary), _sql_section(summary), _answer_section(summary), _pipeline_section(summary),
                _security(summary),
                ["## Export", "", "Every raw score is in `results.jsonl`; `results.csv` is the same data for spreadsheets.", ""]]
    return "\n".join(line for section in sections for line in section)


def _flatten(record: Mapping, prefix: str = "") -> dict:
    """Scores become dotted columns (scores.components.join.f1); other containers become JSON text."""
    flat = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping) and (prefix or key == "scores"):
            flat.update(_flatten(value, f"{name}."))
        elif isinstance(value, (list, tuple, Mapping)):
            flat[name] = json.dumps(value, default=str, ensure_ascii=False)
        else:
            flat[name] = value
    return flat


def export_csv(results: Sequence[Mapping], path) -> None:
    rows = [_flatten(record) for record in results]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_reports(run: EvalRun, scope: str = "all") -> dict:
    """(Re)compute the summary from results.jsonl and write summary.json, report.md, results.csv."""
    results = run.load_results()
    summary = summarize(results, scope=scope)
    run.write_json(run.summary_path, summary)
    run.report_path.write_text(render_markdown(summary, run.config()), encoding="utf-8")
    export_csv(results, run.csv_path)
    return summary
