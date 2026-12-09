"""Small OpenRouter adapter using the OpenAI-compatible client.

Timing is measured here, around each request. The SDK's own silent retries are switched off
(``max_retries=0``): this module retries transient failures itself (rate limits, connection
errors, 5xx, empty completions) so that every attempt, its error and the backoff wait are
recorded instead of being hidden inside one long "latency".
"""
import time

import openai
from openai import OpenAI

from evalql import settings
from evalql.config import LLM_MAX_OUTPUT_TOKENS, LLM_RETRY_BACKOFF_S, LLM_RETRY_MAX_WAIT_S, OPENROUTER_BASE_URL
from evalql.infrastructure.pricing import estimate_cost

_client: OpenAI | None = None

RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError)


class EmptyCompletion(RuntimeError):
    """OpenRouter answered HTTP 200 with an error body and no choices (upstream provider failure)."""


class LLMCallError(RuntimeError):
    """An LLM call failed after every attempt. ``llm`` holds the metrics of the failed call
    (latency, attempts, errors) so the caller can still account for the time it took."""

    def __init__(self, message: str, llm: dict) -> None:
        super().__init__(message)
        self.llm = llm


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        key = settings.api_key()
        if not key:
            raise RuntimeError("The OpenRouter API key is not set. Add it in the Settings tab or in .env.")
        _client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=key, max_retries=0)
    return _client


def reset_client() -> None:
    """Drop the cached client so the next call uses the current API key."""
    global _client
    _client = None


def _system_message(system: str, cache: bool) -> dict:
    """Build the system message; with ``cache`` it carries an OpenRouter cache breakpoint.

    Prompt caching does not shrink the request: the full prompt is sent every time. A provider
    that supports it reuses its work on a prefix it has seen recently and bills those tokens at
    a discount. Some providers cache automatically; Anthropic and Gemini need this marker.
    """
    if not cache:
        return {"role": "system", "content": system}
    return {"role": "system",
            "content": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]}


def _cached_tokens(usage) -> int | None:
    details = getattr(usage, "prompt_tokens_details", None)
    return getattr(details, "cached_tokens", None)


def _cost(model_id: str, usage, prompt_tokens, completion_tokens, cached_tokens) -> tuple[float | None, str | None]:
    """OpenRouter's own figure when present (usage accounting), else an estimate from pricing.json."""
    reported = getattr(usage, "cost", None)
    if reported is not None:
        return float(reported), "openrouter"
    estimated = estimate_cost(model_id, prompt_tokens, completion_tokens, cached_tokens)
    return (estimated, "pricing_table") if estimated is not None else (None, None)


def _retry_wait(error: Exception, attempt: int) -> float:
    """Seconds to wait before the next attempt: the server's Retry-After when given, else exponential backoff."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or {}
    for header, divisor in (("retry-after-ms", 1000), ("retry-after", 1)):
        try:
            value = float(headers.get(header)) / divisor
        except (TypeError, ValueError):
            continue
        return min(max(value, 0.0), LLM_RETRY_MAX_WAIT_S)
    return min(LLM_RETRY_BACKOFF_S * 2 ** attempt, LLM_RETRY_MAX_WAIT_S)


def _request(model_id: str, system: str, user: str, temperature: float, cache_system: bool):
    response = _get_client().chat.completions.create(
        model=model_id,
        messages=[_system_message(system, cache_system), {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=LLM_MAX_OUTPUT_TOKENS,
        extra_body={"usage": {"include": True}})
    if not response.choices:
        error = getattr(response, "error", None) or (getattr(response, "model_extra", None) or {}).get("error")
        raise EmptyCompletion(f"{model_id} returned no completion: {error or 'empty response'}")
    return response


def call_llm(model_id: str, system: str, user: str, temperature: float | None = None,
             cache_system: bool = False) -> dict:
    """Request a completion and normalise metrics used in comparisons (latency, tokens, cost).

    ``latency_s`` is the wall-clock time of the whole call, failed attempts and backoff waits
    included: what the user waited. ``final_attempt_latency_s`` is the request that succeeded.
    Raises ``LLMCallError`` (carrying the same metrics) when every attempt fails. ``temperature``
    defaults to the current setting.
    """
    temperature = settings.temperature() if temperature is None else temperature
    extra_attempts = settings.transport_retries()
    started_at = time.perf_counter()
    errors: list[str] = []
    attempts = 0
    while True:
        attempts += 1
        attempt_started = time.perf_counter()
        try:
            response = _request(model_id, system, user, temperature, cache_system)
            break
        except (*RETRYABLE, EmptyCompletion) as error:
            errors.append(f"{type(error).__name__}: {error}")
            if attempts > extra_attempts:
                raise _failure(model_id, started_at, attempts, errors) from error
            time.sleep(_retry_wait(error, attempts - 1))
        except Exception as error:
            errors.append(f"{type(error).__name__}: {error}")
            raise _failure(model_id, started_at, attempts, errors) from error
    finished_at = time.perf_counter()
    usage = response.usage
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    cached_tokens = _cached_tokens(usage)
    cost_usd, cost_source = _cost(model_id, usage, prompt_tokens, completion_tokens, cached_tokens)
    extra = getattr(response, "model_extra", None) or {}
    return {"text": (response.choices[0].message.content or "").strip(),
            "latency_s": round(finished_at - started_at, 3),
            "final_attempt_latency_s": round(finished_at - attempt_started, 3),
            "transport_attempts": attempts,
            "transport_errors": errors,
            "model": model_id,
            "generation_id": getattr(response, "id", None),
            "provider_name": extra.get("provider"),
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": cost_usd,
            "cost_source": cost_source}


def _failure(model_id: str, started_at: float, attempts: int, errors: list[str]) -> LLMCallError:
    llm = {"model": model_id, "latency_s": round(time.perf_counter() - started_at, 3), "final_attempt_latency_s": None,
           "transport_attempts": attempts, "transport_errors": errors, "generation_id": None, "provider_name": None,
           "prompt_tokens": None, "cached_tokens": None, "completion_tokens": None, "cost_usd": None,
           "cost_source": None, "error": errors[-1]}
    return LLMCallError(errors[-1], llm)
