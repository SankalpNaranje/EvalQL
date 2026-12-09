"""OpenRouter's own view of each LLM call: which provider served it and how long it took there.

``GET /api/v1/generation?id=<gen-id>`` returns, per generation, the provider name, ``latency``
and ``generation_time`` (milliseconds), plus one entry per provider tried when OpenRouter fell
back to another.

The docs only call ``latency`` "total latency". Checked against our own timer on real calls,
``generation_time`` matches the whole request as OpenRouter saw it, and ``latency`` is the
time to the first token, which falls inside it (e.g. ours 2.57 s, generation_time 2.50 s,
latency 1.41 s). So we keep them as ``generation_time_s`` (total at OpenRouter) and
``first_token_s``. Our timer minus ``generation_time_s`` is time spent outside OpenRouter:
network, TLS, and the client.

The record appears some seconds after the completion, so callers fetch it after showing the
result (Chat) or at the end of a run (Evals), never inside a timed stage.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor

from evalql import settings
from evalql.config import (OPENROUTER_BASE_URL, PROVIDER_STATS_RETRY_DELAYS_S,
                        PROVIDER_STATS_TIMEOUT_S)


def _seconds(milliseconds) -> float | None:
    return None if milliseconds is None else round(float(milliseconds) / 1000, 3)


def parse_generation(data: Mapping) -> dict:
    """The fields we keep from OpenRouter's generation record, latencies converted to seconds."""
    fallbacks = [{"provider_name": entry.get("provider_name"), "latency_s": _seconds(entry.get("latency")),
                  "status": entry.get("status")}
                 for entry in data.get("provider_responses") or []]
    return {"provider_name": data.get("provider_name"),
            "first_token_s": _seconds(data.get("latency")),
            "generation_time_s": _seconds(data.get("generation_time")),
            "moderation_latency_s": _seconds(data.get("moderation_latency")),
            "finish_reason": data.get("finish_reason"),
            "provider_attempts": fallbacks,
            "error": None}


def _get(generation_id: str) -> dict:
    url = f"{OPENROUTER_BASE_URL}/generation?{urllib.parse.urlencode({'id': generation_id})}"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {settings.api_key()}"})
    with urllib.request.urlopen(request, timeout=PROVIDER_STATS_TIMEOUT_S) as response:  # noqa: S310 - fixed https URL
        return json.loads(response.read().decode("utf-8"))


def fetch_generation(generation_id: str) -> dict:
    """OpenRouter's stats for one generation. Never raises: a failure is recorded in ``error``.

    The record can lag the completion by several seconds, so a 404 is retried with growing delays.
    """
    last_error = "not fetched"
    for delay in (0.0, *PROVIDER_STATS_RETRY_DELAYS_S):
        if delay:
            time.sleep(delay)
        try:
            return parse_generation(_get(generation_id).get("data") or {})
        except urllib.error.HTTPError as error:
            last_error = f"HTTP {error.code}"
            if error.code != 404 and error.code < 500:
                break   # 401 / 403: retrying will not help
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
            last_error = f"{type(error).__name__}: {error}"
    return {"provider_name": None, "first_token_s": None, "generation_time_s": None, "moderation_latency_s": None,
            "finish_reason": None, "provider_attempts": [], "error": last_error}


def attach_provider_stats(llm_calls: Iterable[dict]) -> None:
    """Add ``provider_stats`` to every call that has an OpenRouter generation id (in parallel)."""
    pending = [call for call in llm_calls if call.get("generation_id") and "provider_stats" not in call]
    if not pending or not settings.api_key():
        return
    with ThreadPoolExecutor(max_workers=min(8, len(pending))) as pool:
        for call, stats in zip(pending, pool.map(lambda call: fetch_generation(call["generation_id"]), pending)):
            call["provider_stats"] = stats
            if stats["provider_name"] and not call.get("provider_name"):
                call["provider_name"] = stats["provider_name"]
