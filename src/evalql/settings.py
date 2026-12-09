"""User-editable runtime settings: the model registry, generation settings and the OpenRouter API key.

Defaults live in ``evalql.config``. The Settings tab saves changes to ``data/settings.json`` (the API
key to ``.env``). Code reads the current values through the functions here, never through the
defaults, so a change made in the UI applies to the next question or eval run without a restart.
"""
from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from evalql.config import (DEFAULT_JUDGE_MODEL, DEFAULT_LLM_TRANSPORT_RETRIES, DEFAULT_MAX_RETRIES,
                        DEFAULT_MODEL_REGISTRY, DEFAULT_TEMPERATURE, ENV_PATH, OPENROUTER_API_KEY_ENV, SETTINGS_PATH)

TEMPERATURE_RANGE = (0.0, 2.0)
RETRIES_RANGE = (0, 5)
MAX_LABEL_LENGTH = 40
# A label is shown in tables and used in result keys and "SQL -> answer" pairs, so it cannot hold
# the pair separators or the key separator.
FORBIDDEN_LABEL_TEXT = ("->", "→", "|")
# OpenRouter slugs: "provider/model", optionally with a ":variant" (e.g. ":free") or a leading "~" alias.
SLUG_PATTERN = re.compile(r"^~?[A-Za-z0-9][\w.\-]*/[\w.\-]+(:[\w.\-]+)?$")


class SettingsError(ValueError):
    """A setting the user entered is not acceptable; the message says why."""


@dataclass(frozen=True)
class Settings:
    models: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODEL_REGISTRY))
    temperature: float = DEFAULT_TEMPERATURE
    max_retries: int = DEFAULT_MAX_RETRIES                   # extra SQL attempts after a validation/execution error
    transport_retries: int = DEFAULT_LLM_TRANSPORT_RETRIES   # extra attempts after a rate limit / 5xx / network error

    def validated(self) -> "Settings":
        """Return self when every value is acceptable; raise SettingsError otherwise."""
        if not self.models:
            raise SettingsError("Keep at least one model in the registry.")
        for label, slug in self.models.items():
            check_model(label, slug)
        low, high = TEMPERATURE_RANGE
        if not low <= self.temperature <= high:
            raise SettingsError(f"Temperature must be between {low:g} and {high:g}.")
        for name, value in (("SQL retries", self.max_retries), ("Transport retries", self.transport_retries)):
            if not RETRIES_RANGE[0] <= value <= RETRIES_RANGE[1]:
                raise SettingsError(f"{name} must be a whole number from {RETRIES_RANGE[0]} to {RETRIES_RANGE[1]}.")
        return self


def check_model(label: str, slug: str) -> None:
    """Raise SettingsError unless ``label`` and ``slug`` make a usable registry entry."""
    if not label or label != label.strip():
        raise SettingsError("The model name cannot be blank or start/end with spaces.")
    if len(label) > MAX_LABEL_LENGTH:
        raise SettingsError(f"The model name can be at most {MAX_LABEL_LENGTH} characters.")
    if any(text in label for text in FORBIDDEN_LABEL_TEXT):
        raise SettingsError("The model name cannot contain '->', '→' or '|'.")
    if not SLUG_PATTERN.match(slug):
        raise SettingsError(f"{slug!r} is not an OpenRouter model slug like 'openai/gpt-4o' or 'vendor/model:free'.")


_lock = threading.Lock()
_current: Settings | None = None


def _read(path: Path) -> Settings:
    """Saved settings over the defaults. A missing, unreadable or invalid file means the defaults."""
    if not path.exists():
        return Settings()
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        defaults = asdict(Settings())
        return Settings(models={str(label): str(slug) for label, slug in saved.get("models", defaults["models"]).items()},
                        temperature=float(saved.get("temperature", defaults["temperature"])),
                        max_retries=int(saved.get("max_retries", defaults["max_retries"])),
                        transport_retries=int(saved.get("transport_retries", defaults["transport_retries"]))).validated()
    except (OSError, ValueError, TypeError, AttributeError):
        return Settings()


def current() -> Settings:
    """The settings in force, loaded from disk on first use."""
    global _current
    with _lock:
        if _current is None:
            _current = _read(SETTINGS_PATH)
        return _current


def save(settings: Settings) -> Settings:
    """Validate, persist and apply new settings."""
    global _current
    settings.validated()
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = SETTINGS_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(asdict(settings), indent=2, ensure_ascii=False), encoding="utf-8")
    with _lock:
        temporary.replace(SETTINGS_PATH)
        _current = settings
    return settings


# --- accessors used by the pipeline, the evals and the UI ---------------------------------------
def model_registry() -> dict[str, str]:
    """Friendly name -> OpenRouter slug (a copy: edit through ``save``)."""
    return dict(current().models)


def default_judge_model() -> str:
    """The configured default judge, or the first registered model if it was removed."""
    registry = current().models
    return DEFAULT_JUDGE_MODEL if DEFAULT_JUDGE_MODEL in registry else next(iter(registry))


def temperature() -> float:
    return current().temperature


def max_retries() -> int:
    return current().max_retries


def transport_retries() -> int:
    return current().transport_retries


# --- OpenRouter API key ------------------------------------------------------------------------
def api_key() -> str | None:
    """The OpenRouter key from the environment (``.env`` is loaded at start-up)."""
    return os.getenv(OPENROUTER_API_KEY_ENV) or None


def masked_api_key() -> str:
    key = api_key()
    if not key:
        return "not set"
    return f"{key[:6]}…{key[-4:]}" if len(key) > 12 else "set"


def save_api_key(key: str, env_path: Path = ENV_PATH) -> None:
    """Write the key to ``.env`` (replacing any earlier value) and apply it to this process.

    An empty key removes it. Callers holding an API client built with the old key must rebuild it
    (``evalql.infrastructure.llm.reset_client``).
    """
    key = key.strip()
    if key and (any(character.isspace() for character in key) or "=" in key or "#" in key):
        raise SettingsError("The API key cannot contain spaces, '=' or '#'.")
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    prefix = f"{OPENROUTER_API_KEY_ENV}="
    kept = [line for line in lines if not line.strip().removeprefix("export ").startswith(prefix)]
    if key:
        kept.append(prefix + key)
    env_path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    if key:
        os.environ[OPENROUTER_API_KEY_ENV] = key
    else:
        os.environ.pop(OPENROUTER_API_KEY_ENV, None)
