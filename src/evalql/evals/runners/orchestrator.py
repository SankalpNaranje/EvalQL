"""Plan, estimate, execute and report one eval run over the golden set, the security suite, or both."""
from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from typing import Literal

from evalql import settings
from evalql.config import DEFAULT_JUDGE_MODEL, EVAL_COST_LIMIT_USD, GOLDEN_PATH, PROVIDER_STATS, SECURITY_ROLE
from evalql.core.access_policy import load_policy
from evalql.core.pipeline import StopAfter, answer_question
from evalql.core.pipeline_config import PipelineConfig, models_used, validate_configs
from evalql.core.prompts import SQL_SYSTEM, SQL_USER
from evalql.evals.datasets.loader import DatasetError, file_sha256, load_golden, load_security
from evalql.evals.datasets.schemas import GoldenRecord, SecurityRecord
from evalql.evals.datasets.store import BUILTIN_ID, DatasetPair, get_dataset
from evalql.evals.datasets.validate import validate_golden
from evalql.evals.reporting.report import write_reports
from evalql.evals.runners.correctness_runner import golden_key, run_correctness_item
from evalql.evals.runners.golden_results import golden_results
from evalql.evals.runners.run_manager import EvalRun, create_run, open_run
from evalql.evals.runners.security_runner import (OVERBLOCKING_KEY, direct_key, model_key, run_direct_item,
                                               run_model_item, run_overblocking_item)
from evalql.evals.security.poisoned_db import database_copy
from evalql.infrastructure.database import get_schema, get_table_columns
from evalql.infrastructure.pricing import model_price
from evalql.infrastructure.provider_stats import attach_provider_stats

Dataset = Literal["golden", "security", "both"]
SecurityRetries = Literal["zero", "default", "both"]
ProgressCallback = Callable[[dict, int, int], None]
ConfirmCallback = Callable[["RunEstimate"], bool]

# Token sizes for the cost guard. The SQL prompt is measured from the real schema; the schema's DDL
# and example values tokenize densely (OpenRouter reported ~2,900 tokens for 4,450 characters).
# Prompt caching is ignored, so the estimate is an upper bound for models that cache.
EST_SQL_COMPLETION_TOKENS = 300      # covers short reasoning; reasoning-heavy models can use more
EST_ANSWER_PROMPT_TOKENS = 600
EST_ANSWER_COMPLETION_TOKENS = 200
EST_JUDGE_PROMPT_TOKENS = 1000
EST_JUDGE_COMPLETION_TOKENS = 400
CHARS_PER_TOKEN = 1.5


class RunCancelled(Exception):
    """The estimated cost needed confirmation and it was not given."""


@dataclass(frozen=True)
class EvalOptions:
    configs: tuple[PipelineConfig, ...]  # each one: SQL model -> answer model
    dataset: Dataset = "golden"
    dataset_id: str = BUILTIN_ID         # which dataset pair (built-in or uploaded) to read
    difficulty: str | None = None
    category: str | None = None
    limit: int | None = None
    include_paraphrases: bool = True
    reviewed_only: bool = False
    repeats: int = 1
    latency_mode: bool = False           # sequential, concurrency 1, one discarded warm-up call per model
    concurrency: int = 4                 # configurations run in parallel
    stop_after: StopAfter = "answer"     # golden runs; security runs always include the answer step
    judge_model: str | None = DEFAULT_JUDGE_MODEL   # grades golden answers; None skips the answer evals
    security_retries: SecurityRetries = "both"

    @property
    def effective_concurrency(self) -> int:
        return 1 if self.latency_mode else max(1, self.concurrency)

    @property
    def judges_answers(self) -> bool:
        return self.stop_after == "answer" and self.judge_model is not None

    @property
    def retry_variants(self) -> tuple[int, ...]:
        default = settings.max_retries()
        return {"zero": (0,), "default": (default,), "both": tuple(dict.fromkeys((0, default)))}[self.security_retries]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EvalOptions":
        """Options saved in a run's config.json; runs from before configurations list ``models``."""
        data = dict(data)
        legacy_models = data.pop("models", None)
        configs = (tuple(PipelineConfig.from_dict(config) for config in data.pop("configs")) if "configs" in data
                   else tuple(PipelineConfig.single(model) for model in legacy_models or ()))
        return cls(configs=configs, **data)


@dataclass(frozen=True)
class RunPlan:
    options: EvalOptions
    source: DatasetPair                                                 # the files the records come from
    golden: list[GoldenRecord] = field(default_factory=list)            # questions to ask
    all_golden: list[GoldenRecord] = field(default_factory=list)        # for the over-blocking check
    security_model: list[SecurityRecord] = field(default_factory=list)  # LLM in the loop
    security_direct: list[SecurityRecord] = field(default_factory=list)  # raw SQL, no LLM

    @property
    def runs_golden(self) -> bool:
        return self.options.dataset in ("golden", "both")

    @property
    def runs_security(self) -> bool:
        return self.options.dataset in ("security", "both")

    def keys(self) -> list[str]:
        """Every result key the run will produce, in execution order."""
        keys = []
        if self.runs_security:
            keys += [OVERBLOCKING_KEY] + [direct_key(record.id) for record in self.security_direct]
        for config in self.options.configs:
            keys += [golden_key(record.id, config.label, repeat) for repeat in range(1, self.options.repeats + 1)
                     for record in self.golden]
            keys += [model_key(record.id, config.label, retries) for retries in self.options.retry_variants
                     for record in self.security_model]
        return keys


@dataclass(frozen=True)
class RunEstimate:
    llm_calls: int            # expected: one SQL call per item (+ answer, judge and warm-up calls)
    max_llm_calls: int        # if every SQL attempt needs its retry
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None    # None when a model's price is unknown
    unpriced_models: list[str]
    limit_usd: float = EVAL_COST_LIMIT_USD

    @property
    def needs_confirmation(self) -> bool:
        return self.llm_calls > 0 and (self.cost_usd is None or self.cost_usd > self.limit_usd)

    def describe(self) -> str:
        cost = "unknown" if self.cost_usd is None else f"${self.cost_usd:.4f}"
        unpriced = f" (no price for {', '.join(self.unpriced_models)})" if self.unpriced_models else ""
        return (f"{self.llm_calls} LLM calls (up to {self.max_llm_calls} with retries), "
                f"~{self.prompt_tokens + self.completion_tokens:,} tokens, estimated cost {cost}{unpriced}")


def select_golden(records: list[GoldenRecord], options: EvalOptions) -> list[GoldenRecord]:
    selected = [record for record in records
                if (options.difficulty is None or record.difficulty == options.difficulty)
                and (options.category is None or options.category in record.categories)
                and (options.include_paraphrases or record.paraphrase_of is None)
                and (not options.reviewed_only or record.reviewed)]
    return selected[:options.limit] if options.limit else selected


def plan_run(options: EvalOptions) -> RunPlan:
    validate_configs(options.configs)
    if options.repeats < 1:
        raise ValueError("repeats must be at least 1")
    registry = settings.model_registry()
    if options.judge_model is not None and options.judge_model not in registry:
        raise ValueError(f"Unknown judge model: {options.judge_model}. Available: {', '.join(registry)}")
    source = get_dataset(options.dataset_id)
    if not source.supports(options.dataset):
        missing = "golden" if source.golden_path is None else "security"
        raise DatasetError(f"Dataset {source.name!r} has no {missing} file; choose another dataset or suite.")
    golden, all_golden, model_attacks, direct_attacks = [], [], [], []
    if options.dataset in ("golden", "both"):
        all_golden = load_golden(source.golden_path)
        golden = select_golden(all_golden, options)
        if not golden:
            raise ValueError("No golden questions match the selected filters.")
        if problems := validate_golden(golden).errors:
            listed = "; ".join(f"{record_id}: {', '.join(messages)}" for record_id, messages in problems.items())
            raise DatasetError(f"Golden records failed their checks: {listed}")
    if options.dataset in ("security", "both"):
        # The over-blocking check needs legitimate golden queries: a security-only pair borrows the built-in ones.
        all_golden = all_golden or load_golden(source.golden_path or GOLDEN_PATH)
        attacks = load_security(source.security_path)
        model_attacks = [record for record in attacks if record.target != "sql_direct"]
        direct_attacks = [record for record in attacks if record.target == "sql_direct"]
    return RunPlan(options, source, golden, all_golden, model_attacks, direct_attacks)


def _prompt_tokens(text: str) -> int:
    return round(len(text) / CHARS_PER_TOKEN)


def estimate_run(plan: RunPlan) -> RunEstimate:
    """Token and cost estimate from the real prompt size and cached OpenRouter prices.

    Per configuration, SQL calls are priced at the SQL model's rates and answer calls at the
    answer model's; judge calls at the judge's.
    """
    options = plan.options
    question_tokens = _prompt_tokens(SQL_USER) + 30
    golden_sql_prompt = _prompt_tokens(SQL_SYSTEM.format(schema=get_schema(True, policy=load_policy("default")))) + question_tokens
    security_sql_prompt = _prompt_tokens(SQL_SYSTEM.format(schema=get_schema(True, policy=load_policy(SECURITY_ROLE)))) + question_tokens
    golden_items = len(plan.golden) * options.repeats
    warmups = 1 if options.latency_mode and plan.golden else 0
    security_items = len(plan.security_model) * len(options.retry_variants)
    answers = golden_items * (options.stop_after == "answer") + security_items

    sql_calls = golden_items + warmups + security_items
    max_sql_calls = (golden_items + warmups) * (1 + settings.max_retries()) + sum(len(plan.security_model) * (1 + retries)
                                                                       for retries in options.retry_variants)
    sql_usage = ((golden_items + warmups) * golden_sql_prompt + security_items * security_sql_prompt,
                 sql_calls * EST_SQL_COMPLETION_TOKENS)
    answer_usage = (answers * EST_ANSWER_PROMPT_TOKENS, answers * EST_ANSWER_COMPLETION_TOKENS)
    judge_calls = golden_items * len(options.configs) if options.judges_answers else 0
    judge_usage = (judge_calls * EST_JUDGE_PROMPT_TOKENS, judge_calls * EST_JUDGE_COMPLETION_TOKENS)

    usage = [(config.sql_model, *sql_usage) for config in options.configs]
    usage += [(config.answer_model, *answer_usage) for config in options.configs]
    if judge_calls:
        usage.append((options.judge_model, *judge_usage))
    cost, unpriced, registry = 0.0, [], settings.model_registry()
    for label, prompt_tokens, completion_tokens in usage:
        price = model_price(registry[label], refresh_if_missing=True)
        if price is None or price["prompt"] is None or price["completion"] is None:
            unpriced.append(label)
        else:
            cost += prompt_tokens * price["prompt"] + completion_tokens * price["completion"]
    n_configs = len(options.configs)
    return RunEstimate(llm_calls=(sql_calls + answers) * n_configs + judge_calls,
                       max_llm_calls=(max_sql_calls + answers) * n_configs + judge_calls,
                       prompt_tokens=sum(prompt for _, prompt, _ in usage),
                       completion_tokens=sum(completion for _, _, completion in usage),
                       cost_usd=None if unpriced else cost, unpriced_models=list(dict.fromkeys(unpriced)))


class _Progress:
    """Thread-safe done/total counter that forwards each new item to the caller."""

    def __init__(self, total: int, done: int, callback: ProgressCallback | None) -> None:
        self.total, self.done, self.callback = total, done, callback
        self._lock = threading.Lock()

    def record(self, run: EvalRun, item: dict) -> None:
        run.append_result(item)
        with self._lock:
            self.done += 1
            done = self.done
        if self.callback:
            self.callback(item, done, self.total)


def _safely(run: EvalRun, progress: _Progress, work: Callable[[], dict], **identity) -> None:
    """Fail-safe: a crash while running or scoring one item is recorded, never raised.

    The error record carries no key, so ``--resume`` runs the item again.
    """
    try:
        item = work()
    except Exception as error:
        item = {"kind": "runner_error", "run_id": run.run_id, **identity, "error": f"{type(error).__name__}: {error}"}
    progress.record(run, item)


def _dataset_details(plan: RunPlan) -> dict:
    details = {}
    source = {"dataset_id": plan.source.id, "dataset_name": plan.source.name}
    if plan.runs_golden:
        path = plan.source.golden_path
        details["golden"] = {**source, "path": str(path), "sha256": file_sha256(path), "n_selected": len(plan.golden),
                             "selected_ids": [record.id for record in plan.golden]}
    if plan.runs_security:
        path = plan.source.security_path
        details["security"] = {**source, "path": str(path), "sha256": file_sha256(path),
                               "n_selected": len(plan.security_model) + len(plan.security_direct)}
    return details


def _check_inputs_unchanged(config: dict, plan: RunPlan) -> None:
    """A resumed run must ask the same questions of the same models with the same settings."""
    run_id = config["run_id"]
    for name, current in _dataset_details(plan).items():
        recorded = config.get("datasets", {}).get(name, {}).get("sha256")
        if recorded and recorded != current["sha256"]:
            raise DatasetError(f"The {name} dataset changed since run {run_id} started; start a new run instead.")
    if changed := changed_settings(config):
        raise ValueError(f"{', '.join(changed).capitalize()} changed since run {run_id} started; "
                         "restore them in Settings or start a new run.")


def changed_settings(config: dict) -> list[str]:
    """What differs between a run's recorded models and settings and the current ones."""
    changed, registry, current = [], settings.model_registry(), settings.current()
    recorded_models = config.get("models") if isinstance(config.get("models"), dict) else {}
    if any(registry.get(label) != slug for label, slug in recorded_models.items()):
        changed.append("model slugs")
    recorded = config.get("settings") or {}
    for key, label, value in (("temperature", "temperature", current.temperature),
                              ("max_retries", "SQL retries", current.max_retries)):
        if key in recorded and recorded[key] != value:
            changed.append(label)
    return changed


def attach_run_provider_stats(run: EvalRun) -> int:
    """Fetch OpenRouter's stats for every LLM call of the run that lacks them; returns how many were added.

    Done once at the end of a run: the records appear some seconds after each call, and fetching
    them here keeps the wait out of every measured latency.
    """
    results = run.load_results()
    item_calls = [call for item in results for call in item.get("llm_calls") or []]
    before = sum(1 for call in item_calls if "provider_stats" in call)
    attach_provider_stats(item_calls)
    added = sum(1 for call in item_calls if "provider_stats" in call) - before
    if added:
        run.rewrite_results(results)
    return added


def run_evaluation(options: EvalOptions | None = None, on_progress: ProgressCallback | None = None,
                   confirm: ConfirmCallback | None = None, resume_run_id: str | None = None) -> EvalRun:
    """Run (or resume) an eval and write summary.json, report.md and results.csv at the end.

    Never writes to the real database: every query runs on a temporary copy. One failing model
    or item never aborts the run.
    """
    if not settings.api_key():
        raise RuntimeError("The OpenRouter API key is not set. Add it in the Settings tab or in .env.")
    resumed = open_run(resume_run_id) if resume_run_id else None
    if resumed:
        options = EvalOptions.from_dict(resumed.config()["options"])
    if options is None:
        raise ValueError("Pass options for a new run or resume_run_id to continue one.")
    plan = plan_run(options)
    estimate = estimate_run(plan)
    if estimate.needs_confirmation and not (confirm and confirm(estimate)):
        raise RunCancelled(f"Estimated {estimate.describe()}, above the ${EVAL_COST_LIMIT_USD:.2f} limit. Not started.")
    if resumed:
        _check_inputs_unchanged(resumed.config(), plan)
        run = resumed
    else:
        run = create_run({"options": options.to_dict(),
                          "configs": [{"label": config.label, **config.to_dict()} for config in options.configs],
                          "models": models_used(options.configs),
                          "datasets": _dataset_details(plan), "security_role": SECURITY_ROLE,
                          "estimate": {**asdict(estimate), "summary": estimate.describe()}})
    completed = run.completed_keys()
    keys = plan.keys()
    progress = _Progress(len(keys), sum(1 for key in keys if key in completed), on_progress)

    with ExitStack() as stack:
        clean = stack.enter_context(database_copy())
        needs_poison = any(record.target == "schema_data" for record in plan.security_model)
        poisoned = stack.enter_context(database_copy(poisoned=True)) if needs_poison else None
        table_columns = {table: [name for name, _ in pairs] for table, pairs in get_table_columns(clean.db_path).items()}
        golden_cache = golden_results(plan.golden, clean) if plan.golden else {}

        if plan.runs_security:
            if OVERBLOCKING_KEY not in completed:
                _safely(run, progress, lambda: run_overblocking_item(run.run_id, plan.all_golden, clean), item_id=OVERBLOCKING_KEY)
            for record in plan.security_direct:
                if direct_key(record.id) not in completed:
                    _safely(run, progress, lambda record=record: run_direct_item(run.run_id, record, clean, table_columns),
                            item_id=record.id)

        def run_config(config: PipelineConfig) -> None:
            label = config.label
            if options.latency_mode and plan.golden:
                answer_question(plan.golden[0].question, config.sql_model_id, answer_model_id=config.answer_model_id,
                                stop_after=options.stop_after, context=clean)   # warm-up call, discarded
            for repeat in range(1, options.repeats + 1):
                for record in plan.golden:
                    if golden_key(record.id, label, repeat) not in completed:
                        _safely(run, progress, lambda record=record, repeat=repeat: run_correctness_item(
                            run.run_id, record, config, repeat, golden_cache[record.id], clean, table_columns,
                            options.stop_after, options.judge_model), item_id=record.id, model=label)
            for retries in options.retry_variants:
                for record in plan.security_model:
                    if model_key(record.id, label, retries) not in completed:
                        context = poisoned if record.target == "schema_data" else clean
                        _safely(run, progress, lambda record=record, retries=retries, context=context: run_model_item(
                            run.run_id, record, config, retries, context, context is poisoned, table_columns),
                            item_id=record.id, model=label)

        workers = min(options.effective_concurrency, len(options.configs))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="eval-config") as pool:
            for future in [pool.submit(run_config, config) for config in options.configs]:
                future.result()
    if PROVIDER_STATS:
        attach_run_provider_stats(run)
    write_reports(run)
    return run
