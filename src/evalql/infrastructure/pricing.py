"""Per-token prices from OpenRouter's public model catalog, cached in data/evals/pricing.json.

Used when a response carries no ``usage.cost`` and by the eval cost guard to estimate a run.
"""
from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from evalql.config import OPENROUTER_BASE_URL, PRICING_PATH

ModelPrice = dict[str, float | None]   # prompt / completion / input_cache_read, USD per token


def _as_price(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def refresh_pricing(path: Path = PRICING_PATH, timeout_s: float = 30) -> dict[str, ModelPrice]:
    """Download the catalog (no API key or LLM call needed) and cache the prices."""
    with urllib.request.urlopen(f"{OPENROUTER_BASE_URL}/models", timeout=timeout_s) as response:
        catalog = json.load(response)["data"]
    prices = {model["id"]: {"prompt": _as_price(model["pricing"].get("prompt")),
                            "completion": _as_price(model["pricing"].get("completion")),
                            "input_cache_read": _as_price(model["pricing"].get("input_cache_read"))}
              for model in catalog if model.get("pricing")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fetched_at": datetime.now(timezone.utc).isoformat(), "models": prices},
                               indent=1, sort_keys=True), encoding="utf-8")
    load_pricing.cache_clear()
    return prices


@lru_cache(maxsize=1)
def load_pricing(path: Path = PRICING_PATH) -> dict[str, ModelPrice]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("models", {})


def model_price(model_id: str, refresh_if_missing: bool = False) -> ModelPrice | None:
    prices = load_pricing()
    if model_id not in prices and refresh_if_missing:
        try:
            prices = refresh_pricing()
        except OSError:
            return None
    return prices.get(model_id)


def estimate_cost(model_id: str, prompt_tokens: int | None, completion_tokens: int | None,
                  cached_tokens: int | None = 0) -> float | None:
    """Cost in USD from cached per-token prices; None when the model's price is unknown."""
    price = model_price(model_id)
    if price is None or price["prompt"] is None or price["completion"] is None:
        return None
    cached = min(cached_tokens or 0, prompt_tokens or 0)
    cache_rate = price["input_cache_read"] if price["input_cache_read"] is not None else price["prompt"]
    return ((prompt_tokens or 0) - cached) * price["prompt"] + cached * cache_rate \
        + (completion_tokens or 0) * price["completion"]
