"""Latency percentiles, token usage and cost, per pipeline step or for the whole pipeline.

``steps`` selects which LLM calls count: ("sql_generation",), ("answer_generation",), or None
for every call of the question. Only questions that made a call in those steps are counted.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

PERCENTILES = (50, 90, 95, 99)
LOW_CONFIDENCE_N = {95: 20, 99: 100}   # P95 needs n >= 20 and P99 n >= 100 to be trusted
SQL_STEP, ANSWER_STEP = "sql_generation", "answer_generation"

Steps = Sequence[str] | None


def percentiles(values: Sequence[float | None]) -> dict:
    """P50/P90/P95/P99 (numpy linear interpolation) with n, spread and low-confidence flags."""
    data = [float(value) for value in values if value is not None]
    n = len(data)
    summary: dict = {"n": n}
    for q in PERCENTILES:
        summary[f"p{q}"] = float(np.percentile(data, q, method="linear")) if data else None
    for q, minimum in LOW_CONFIDENCE_N.items():
        summary[f"p{q}_low_confidence"] = n < minimum
    summary.update({"min": min(data) if data else None, "median": float(np.median(data)) if data else None,
                    "max": max(data) if data else None, "mean": float(np.mean(data)) if data else None})
    return summary


def calls(item: Mapping, steps: Steps = None) -> list[Mapping]:
    return [call for call in item.get("llm_calls") or [] if steps is None or call.get("step") in steps]


def step_latency(item: Mapping, step: str, first_attempt_only: bool = False) -> float | None:
    """Summed LLM latency of one step (all attempts, or the first one only)."""
    selected = calls(item, (step,))
    if first_attempt_only:
        selected = selected[:1]
    latencies = [call["latency_s"] for call in selected if call.get("latency_s") is not None]
    return sum(latencies) if latencies else None


def repeat_spread(items: Sequence[Mapping]) -> dict | None:
    """Spread across repeats: min / median / max of each repeat's median end-to-end latency."""
    by_repeat: dict[int, list[float]] = defaultdict(list)
    for item in items:
        if item.get("total_latency_s") is not None:
            by_repeat[item.get("repeat", 1)].append(item["total_latency_s"])
    if len(by_repeat) < 2:
        return None
    medians = [float(np.median(values)) for values in by_repeat.values()]
    return {"repeats": len(medians), "min": min(medians), "median": float(np.median(medians)), "max": max(medians)}


TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "cached_tokens")


def _reports_usage(item_calls: Sequence[Mapping]) -> bool:
    return any(call.get("prompt_tokens") is not None or call.get("completion_tokens") is not None for call in item_calls)


def token_usage(items: Sequence[Mapping], steps: Steps = None) -> dict:
    """Mean input, output, total and cached tokens per question, retries included.

    Means cover only questions whose calls reported usage; ``n_unknown`` counts the rest so a
    missing figure is never averaged in as 0.
    """
    relevant = [calls(item, steps) for item in items if calls(item, steps)]
    measured = [item_calls for item_calls in relevant if _reports_usage(item_calls)]
    usage: dict = {"n": len(measured), "n_unknown": len(relevant) - len(measured)}
    if not measured:
        return {**usage, "mean_input_tokens": None, "mean_output_tokens": None, "mean_total_tokens": None,
                "mean_cached_tokens": None}
    totals = defaultdict(int)
    for item_calls in measured:
        for call in item_calls:
            for key in TOKEN_KEYS:
                totals[key] += call.get(key) or 0
    usage["mean_input_tokens"] = totals["prompt_tokens"] / len(measured)
    usage["mean_output_tokens"] = totals["completion_tokens"] / len(measured)
    usage["mean_total_tokens"] = usage["mean_input_tokens"] + usage["mean_output_tokens"]
    usage["mean_cached_tokens"] = totals["cached_tokens"] / len(measured)
    return usage


def billed_by_openrouter(item: Mapping, steps: Steps = None) -> bool:
    """True when every priced call of the question carries OpenRouter's billed cost, not an estimate."""
    sources = {call.get("cost_source") for call in calls(item, steps) if call.get("cost_usd") is not None}
    return sources == {"openrouter"}


def item_cost(item: Mapping, steps: Steps = None) -> float | None:
    costs = [call["cost_usd"] for call in calls(item, steps) if call.get("cost_usd") is not None]
    return sum(costs) if costs else None


def cost_metrics(items: Sequence[Mapping], correct: int | None = None, steps: Steps = None) -> dict:
    """Mean cost per question, total cost, and (when ``correct`` is given) cost per correct question.

    Questions without any known cost are left out of the mean and counted in ``n_unknown``.
    ``source`` says where the figures come from: ``actual`` (OpenRouter's billed cost for every
    question), ``estimated`` (the cached price table), ``mixed``, or None when nothing is known.
    """
    relevant = [item for item in items if calls(item, steps)]
    known = [(item, cost) for item in relevant if (cost := item_cost(item, steps)) is not None]
    total = float(sum(cost for _, cost in known))
    n_actual = sum(billed_by_openrouter(item, steps) for item, _ in known)
    source = None if not known else "actual" if n_actual == len(known) else "estimated" if n_actual == 0 else "mixed"
    return {"n_known": len(known), "n_unknown": len(relevant) - len(known),
            "n_actual": n_actual, "n_estimated": len(known) - n_actual, "source": source,
            "mean_cost_per_query": total / len(known) if known else None,
            "total_cost": total if known else None,
            "cost_per_correct": (total / correct) if known and correct else None}


def _client_latency(call: Mapping) -> float | None:
    """Our timer for the request that succeeded (older records only have the whole call)."""
    value = call.get("final_attempt_latency_s")
    return call.get("latency_s") if value is None else value


def provider_latency(items: Sequence[Mapping], steps: Steps = None) -> dict:
    """Per LLM call: OpenRouter's own timings next to ours, transport retries, and a split by provider.

    ``at_openrouter`` is OpenRouter's generation_time (the request as OpenRouter saw it) and
    ``first_token`` its time to first token. ``outside_openrouter`` is our timer for the successful
    request minus ``at_openrouter``: network, TLS and client time between this machine and OpenRouter.
    ``retry_overhead`` is time lost to failed attempts and backoff waits before a call succeeded.
    """
    item_calls = [call for item in items for call in calls(item, steps)]
    succeeded = [call for call in item_calls if not call.get("error")]
    with_stats = [call for call in succeeded if (call.get("provider_stats") or {}).get("error") is None
                  and call.get("provider_stats")]
    stats_errors = Counter(call["provider_stats"]["error"] for call in succeeded
                           if (call.get("provider_stats") or {}).get("error"))
    retried = [call for call in item_calls if (call.get("transport_attempts") or 1) > 1]

    def outside(call: Mapping) -> float | None:
        ours, theirs = _client_latency(call), call["provider_stats"].get("generation_time_s")
        return None if ours is None or theirs is None else ours - theirs

    by_provider: dict[str, list[Mapping]] = defaultdict(list)
    for call in succeeded:
        by_provider[call.get("provider_name") or (call.get("provider_stats") or {}).get("provider_name") or "unknown"].append(call)
    return {
        "n_calls": len(item_calls), "n_failed": len(item_calls) - len(succeeded), "n_with_stats": len(with_stats),
        "n_with_generation_id": sum(1 for call in succeeded if call.get("generation_id")),
        "stats_errors": dict(stats_errors.most_common()),
        "client": percentiles([_client_latency(call) for call in succeeded]),
        "at_openrouter": percentiles([call["provider_stats"].get("generation_time_s") for call in with_stats]),
        "first_token": percentiles([call["provider_stats"].get("first_token_s") for call in with_stats]),
        "outside_openrouter": percentiles([outside(call) for call in with_stats]),
        "n_retried": len(retried),
        "retry_overhead": percentiles([call["latency_s"] - call["final_attempt_latency_s"] for call in retried
                                       if call.get("latency_s") is not None and call.get("final_attempt_latency_s") is not None]),
        "by_provider": {
            name: {"n": len(group),
                   "client": percentiles([_client_latency(call) for call in group]),
                   "at_openrouter": percentiles([(call.get("provider_stats") or {}).get("generation_time_s") for call in group]),
                   "first_token": percentiles([(call.get("provider_stats") or {}).get("first_token_s") for call in group]),
                   "n_fallbacks": sum(1 for call in group if len((call.get("provider_stats") or {}).get("provider_attempts") or []) > 1)}
            for name, group in sorted(by_provider.items(), key=lambda pair: -len(pair[1]))},
    }
