"""Budget fit: compare each model's measured results with the targets a company sets for its use.

Targets are not an LLM spending limit. They state what the business expects, e.g. "100 questions
should cost at most $0.50, P95 latency should stay under 6 s, and at least 85% of the SQL should be
right". Every model in a run is checked against them and the best fit is recommended.

Measured values come from the run summary:
- cost: the whole pipeline's mean cost per question (SQL, retries and answer; not the judge) x N
- latency: the whole pipeline's end-to-end latency (mean, P50 or P95)
- accuracy: SQL execution accuracy (lenient)
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

LatencyStat = Literal["mean", "p50", "p95"]
Status = Literal["pass", "fail", "unknown", "unset"]
LATENCY_STATS: tuple[LatencyStat, ...] = ("mean", "p50", "p95")
UNKNOWN_PENALTY = 0.5   # an unmeasured target counts as half a miss when ranking models that miss


@dataclass(frozen=True)
class Targets:
    questions: int = 100
    cost_usd: float | None = None        # budget for `questions` questions
    latency_s: float | None = None
    latency_stat: LatencyStat = "p95"
    min_accuracy: float | None = None    # 0..1

    def is_set(self) -> bool:
        return any(value is not None for value in (self.cost_usd, self.latency_s, self.min_accuracy))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping | None) -> "Targets":
        data = data or {}
        stat = data.get("latency_stat", "p95")

        def number(key: str) -> float | None:
            value = data.get(key)
            return None if value is None else float(value)

        return cls(questions=max(1, int(data.get("questions") or 100)), cost_usd=number("cost_usd"),
                   latency_s=number("latency_s"), latency_stat=stat if stat in LATENCY_STATS else "p95",
                   min_accuracy=number("min_accuracy"))


def load_targets(path: Path) -> Targets | None:
    try:
        return Targets.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


def save_targets(path: Path, targets: Targets) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(targets.to_dict(), indent=2), encoding="utf-8")


@dataclass(frozen=True)
class Check:
    """One target for one model: the measured value, the target, and whether it is met."""
    status: Status
    measured: float | None
    target: float | None
    miss: float = 0.0   # relative shortfall when failed: 0.2 = 20% worse than the target


@dataclass(frozen=True)
class ModelFit:
    model: str
    n_questions: int
    accuracy: Check
    cost: Check
    latency: Check
    cost_source: str | None = None
    latency_low_confidence: bool = False
    reliability: float | None = None
    checks_set: int = 0
    checks_passed: int = 0
    shortfall: float = 0.0
    failed: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)

    @property
    def meets_all(self) -> bool:
        return self.checks_set > 0 and self.checks_passed == self.checks_set


def _at_most(measured: float | None, target: float | None) -> Check:
    if target is None:
        return Check("unset", measured, None)
    if measured is None:
        return Check("unknown", None, target)
    if measured <= target:
        return Check("pass", measured, target)
    return Check("fail", measured, target, (measured - target) / target if target > 0 else 1.0)


def _at_least(measured: float | None, target: float | None) -> Check:
    if target is None:
        return Check("unset", measured, None)
    if measured is None:
        return Check("unknown", None, target)
    if measured >= target:
        return Check("pass", measured, target)
    return Check("fail", measured, target, (target - measured) / target if target > 0 else 1.0)


def assess_model(model: str, data: Mapping, targets: Targets) -> ModelFit | None:
    sql, pipeline = data.get("sql") or {}, data.get("pipeline") or {}
    if not pipeline:
        return None
    cost_per_question = (pipeline.get("cost") or {}).get("mean_cost_per_query")
    latency = pipeline.get("latency") or {}
    checks = {"accuracy": _at_least(sql.get("ex_lenient"), targets.min_accuracy),
              "cost": _at_most(None if cost_per_question is None else cost_per_question * targets.questions, targets.cost_usd),
              "latency": _at_most(latency.get(targets.latency_stat), targets.latency_s)}
    active = {name: check for name, check in checks.items() if check.status != "unset"}
    failed = [name for name, check in active.items() if check.status == "fail"]
    unknown = [name for name, check in active.items() if check.status == "unknown"]
    shortfall = sum(check.miss for check in active.values()) + UNKNOWN_PENALTY * len(unknown)
    return ModelFit(model, pipeline.get("n") or 0, checks["accuracy"], checks["cost"], checks["latency"],
                    cost_source=(pipeline.get("cost") or {}).get("source"),
                    latency_low_confidence=bool(latency.get(f"{targets.latency_stat}_low_confidence")),
                    reliability=pipeline.get("reliability"), checks_set=len(active),
                    checks_passed=sum(1 for check in active.values() if check.status == "pass"),
                    shortfall=shortfall, failed=failed, unknown=unknown)


def _rank_key(fit: ModelFit) -> tuple:
    """Models meeting every target first (most accurate, then cheapest, then fastest), then the
    models that miss, closest miss first."""
    accuracy = fit.accuracy.measured if fit.accuracy.measured is not None else -1.0
    cost = fit.cost.measured if fit.cost.measured is not None else float("inf")
    latency = fit.latency.measured if fit.latency.measured is not None else float("inf")
    return (not fit.meets_all, fit.shortfall, -accuracy, cost, latency)


def assess(summary: Mapping | None, targets: Targets) -> list[ModelFit]:
    """Every model of the run checked against the targets, best fit first."""
    fits = [fit for model, data in ((summary or {}).get("per_model") or {}).items()
            if (fit := assess_model(model, data, targets)) is not None]
    return sorted(fits, key=_rank_key)


TARGET_NAMES = {"accuracy": "accuracy", "cost": "cost", "latency": "latency"}


def recommendation(fits: list[ModelFit], targets: Targets) -> tuple[str | None, str]:
    """The model to use and why, in one sentence. (None, reason) when nothing can be recommended."""
    if not targets.is_set():
        return None, "Set at least one target to get a recommendation."
    if not fits:
        return None, "No golden-set results yet: run the Golden set to compare models against the targets."
    best = fits[0]
    passing = [fit for fit in fits if fit.meets_all]
    if passing:
        others = len(passing) - 1
        tail = f" {others} other model(s) also meet every target; this one ranks first on accuracy, then cost, then latency." \
            if others else " It is the only model that meets every target."
        return best.model, f"{best.model} meets every target.{tail}"
    parts = []
    if best.failed:
        parts.append("misses on " + ", ".join(TARGET_NAMES[name] for name in best.failed))
    if best.unknown:
        parts.append("has no measured " + ", ".join(TARGET_NAMES[name] for name in best.unknown))
    return best.model, (f"No model meets every target. Closest: {best.model}, which {' and '.join(parts)}. "
                        "Relax a target or try other models.")
