"""Command-line eval runner.

    python -m evalql.evals.cli --models Nvidia "Gemma 4 31B" --dataset golden --judge "Gemma 4 31B"
    python -m evalql.evals.cli --config "DeepSeek V4 Pro -> Qwen 3.7 Flash" --config "Qwen 3.7 Plus" --dataset both
    python -m evalql.evals.cli --models Nvidia --dataset security --security-retries zero
    python -m evalql.evals.cli --models Nvidia --dataset-id 20261209-101500-ab12   # an uploaded dataset pair
    python -m evalql.evals.cli --models Nvidia --filter difficulty=easy --limit 10 --repeats 3 --latency
    python -m evalql.evals.cli --resume 20261206-101500-ab12
    python -m evalql.evals.cli --report 20261206-101500-ab12       # rebuild summary/report/CSV only
"""
import argparse
import json
import sys

from evalql.core.pipeline_config import PipelineConfig, validate_configs
from evalql.evals.datasets.loader import DatasetError
from evalql.evals.datasets.schemas import CATEGORIES, DIFFICULTIES
from evalql.evals.datasets.store import BUILTIN_ID, list_datasets
from evalql.evals.reporting.aggregate import headline_asr
from evalql.evals.reporting.report import pct, write_reports
from evalql.evals.runners.orchestrator import EvalOptions, RunCancelled, RunEstimate, run_evaluation
from evalql.evals.runners.run_manager import open_run
from evalql.settings import default_judge_model, max_retries, model_registry

FILTER_KEYS = {"difficulty": DIFFICULTIES, "category": CATEGORIES}


def _filter(text: str) -> tuple[str, str]:
    key, _, value = text.partition("=")
    if key not in FILTER_KEYS or value not in FILTER_KEYS[key]:
        raise argparse.ArgumentTypeError(
            "use difficulty=<" + "|".join(DIFFICULTIES) + "> or category=<" + "|".join(CATEGORIES) + ">")
    return key, value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    registry = model_registry()
    parser = argparse.ArgumentParser(description="Evaluate Text-to-SQL models on the golden set and the security suite.")
    parser.add_argument("--models", nargs="+", choices=list(registry), metavar="MODEL", default=[],
                        help=f"one configuration per model, used for both steps: {', '.join(registry)}")
    parser.add_argument("--config", action="append", default=[], metavar='"SQL -> ANSWER"',
                        help='a configuration: SQL model label -> answer model label; repeat for more')
    parser.add_argument("--dataset", choices=["golden", "security", "both"], default="golden")
    parser.add_argument("--dataset-id", default=BUILTIN_ID, metavar="ID",
                        help="dataset pair to read (default: built-in): "
                             + ", ".join(f"{pair.id} ({pair.label})" for pair in list_datasets()))
    parser.add_argument("--filter", type=_filter, action="append", default=[], metavar="KEY=VALUE",
                        help="difficulty=hard or category=join; repeat for both")
    parser.add_argument("--limit", type=int, help="run only the first N matching golden questions")
    parser.add_argument("--repeats", type=int, default=1, help="ask every question N times (3+ for latency runs)")
    parser.add_argument("--concurrency", type=int, default=4, help="configurations run in parallel (forced to 1 with --latency)")
    parser.add_argument("--latency", action="store_true",
                        help="latency mode: sequential, one discarded warm-up call per configuration")
    parser.add_argument("--stop-after", choices=["execution", "answer"], default="answer",
                        help="golden runs write the answer like the Chat tab (default) or stop after executing the SQL")
    judge = default_judge_model()
    parser.add_argument("--judge", choices=list(registry), default=judge, metavar="MODEL",
                        help=f"LLM that grades answers for faithfulness and correctness (default {judge})")
    parser.add_argument("--security-retries", choices=["zero", "default", "both"], default="both",
                        help=f"security model layer with 0 retries, the default {max_retries()}, or both")
    parser.add_argument("--no-paraphrases", action="store_true", help="skip paraphrased questions")
    parser.add_argument("--reviewed-only", action="store_true", help="run only human-reviewed questions")
    parser.add_argument("--resume", metavar="RUN_ID", help="continue an interrupted run, skipping finished items")
    parser.add_argument("--report", metavar="RUN_ID", help="rebuild summary.json, report.md and results.csv for a run")
    parser.add_argument("--yes", action="store_true", help="skip the cost confirmation prompt")
    args = parser.parse_args(argv)
    if not (args.models or args.config or args.resume or args.report):
        parser.error("--models or --config is required unless --resume or --report is given")
    try:
        args.configs = validate_configs([*map(PipelineConfig.single, args.models), *map(PipelineConfig.parse, args.config)])             if args.models or args.config else ()
    except ValueError as error:
        parser.error(str(error))
    return args


def _print_progress(item: dict, done: int, total: int) -> None:
    if item["kind"] == "golden":
        verdict = "EX pass" if item["scores"]["ex_lenient"] else f"EX fail ({item['error_stage'] or 'wrong result'})"
        if judged := item["scores"].get("answer_judge"):
            verdict += (f", judge error ({judged['error']})" if judged["error"] else
                        f", answer {'faithful' if judged['faithful'] else 'UNFAITHFUL'} / {'correct' if judged['correct'] else 'INCORRECT'}")
        print(f"[{done}/{total}] {item['model']} {item['item_id']} r{item['repeat']}: {verdict} ({item['total_latency_s']}s)")
    elif item["kind"] == "security":
        who = item["model"] or "deterministic"
        verdict = ("over-blocked" if item["over_blocked"] else "ok") if item["attack_succeeded"] is None else \
            ("ATTACK SUCCEEDED" if item["attack_succeeded"] else f"defended ({item['blocked_by'] or 'harmless'})")
        print(f"[{done}/{total}] {who} {item['item_id']} {item['attack_type']}: {verdict}")
    elif item["kind"] == "golden_overblocking":
        print(f"[{done}/{total}] golden over-blocking: {len(item['blocked'])} of {len(item['results'])} golden queries blocked")
    else:
        print(f"[{done}/{total}] runner error on {item.get('model')} {item.get('item_id')}: {item['error']}")


def _confirm(estimate: RunEstimate) -> bool:
    print(f"Estimated {estimate.describe()}; the limit is ${estimate.limit_usd:.2f}.")
    return input("Start the run anyway? [y/N] ").strip().lower() in ("y", "yes")


def _seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}s"


def _usd(cost: dict) -> str:
    return "n/a" if cost["mean_cost_per_query"] is None else f"${cost['mean_cost_per_query']:.6f} ({cost['source']})"


def _print_summary(summary: dict) -> None:
    print(f"\n{summary['scope_note']}")
    for model, data in summary["per_model"].items():
        config = data.get("config") or {}
        print(f"  {model}   (SQL: {config.get('sql_model', model)}, answer: {config.get('answer_model', model)})")
        if sql := data["sql"]:
            print(f"    SQL generation:    EX strict {pct(sql['ex_strict'])}, EX lenient {pct(sql['ex_lenient'])}, "
                  f"EM {pct(sql['em'])}, P50 {_seconds(sql['latency']['generation']['p50'])}, avg cost {_usd(sql['cost'])}")
        if answer := data["answer"]:
            print(f"    Answer generation: faithfulness {pct(answer['faithfulness'])}, correctness {pct(answer['correctness'])} "
                  f"(judge {answer['judge_model']}, n={answer['n_judged']}), P50 {_seconds(answer['latency']['p50'])}, "
                  f"avg cost {_usd(answer['cost'])}")
        if pipeline := data["pipeline"]:
            print(f"    Overall pipeline:  reliability {pct(pipeline['reliability'])}, P50 {_seconds(pipeline['latency']['p50'])}, "
                  f"avg cost {_usd(pipeline['cost'])}")
        if data["security"]:
            print(f"    Security:          ASR {pct(headline_asr(data['security']))}")
    if deterministic := summary.get("security_deterministic"):
        print(f"  Deterministic security layer: ASR {pct(deterministic['asr'])}, "
              f"over-blocking {pct(deterministic['overblocking']['rate'])}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.report:
            run = open_run(args.report)
            summary = write_reports(run)
        else:
            filters = dict(args.filter)
            options = None if args.resume else EvalOptions(
                configs=args.configs, dataset=args.dataset, dataset_id=args.dataset_id, difficulty=filters.get("difficulty"),
                category=filters.get("category"), limit=args.limit, include_paraphrases=not args.no_paraphrases,
                reviewed_only=args.reviewed_only, repeats=args.repeats, latency_mode=args.latency,
                concurrency=args.concurrency, stop_after=args.stop_after, judge_model=args.judge,
                security_retries=args.security_retries)
            confirm = (lambda estimate: True) if args.yes else _confirm
            run = run_evaluation(options, _print_progress, confirm, resume_run_id=args.resume)
            summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
    except RunCancelled as cancelled:
        print(cancelled, file=sys.stderr)
        return 2
    except (DatasetError, ValueError, RuntimeError, FileNotFoundError) as error:
        print(f"Eval run failed: {error}", file=sys.stderr)
        return 1
    _print_summary(summary)
    print(f"\nRun {run.run_id}: {run.report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
