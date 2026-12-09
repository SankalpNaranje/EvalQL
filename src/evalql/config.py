"""Central configuration: paths, defaults and tunables.

The model registry, temperature, retries and the OpenRouter API key can be changed from the
Settings tab: read their current values through ``evalql.settings``, not the defaults below.
"""
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[2]   # project root: src/evalql/config.py -> evalql_app/
DB_PATH = BASE_DIR / "data" / "database.db"
LOG_PATH = BASE_DIR / "logs" / "runs.jsonl"
SCHEMA_NOTES_PATH = BASE_DIR / "data" / "schema_notes.md"   # optional; appended to the schema prompt
ACCESS_POLICY_PATH = BASE_DIR / "config" / "access_policy.yaml"
EVALS_DIR = BASE_DIR / "data" / "evals"
GOLDEN_PATH = EVALS_DIR / "golden.jsonl"
SECURITY_PATH = EVALS_DIR / "security.jsonl"
PRICING_PATH = EVALS_DIR / "pricing.json"
EVAL_CACHE_DIR = EVALS_DIR / "cache"
EVAL_RUNS_DIR = EVALS_DIR / "runs"
BUDGET_TARGETS_PATH = EVALS_DIR / "targets.json"   # last budget targets used; each run keeps its own copy
DATASETS_DIR = EVALS_DIR / "datasets"              # uploaded dataset pairs, one folder each
SETTINGS_PATH = BASE_DIR / "data" / "settings.json"   # settings saved from the Settings tab
ENV_PATH = BASE_DIR / ".env"                       # where the Settings tab saves the API key

# --- OpenRouter ---
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"   # read from the environment / .env by evalql.settings.api_key()
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"



DEFAULT_MODEL_REGISTRY = {
    # Free tiers: rate-limited and queued, so their latency is not representative.
    "Nvidia": "nvidia/nemotron-3-ultra-550b-a55b:free",
    "Gemma 4 31B": "google/gemma-4-31b-it:free",
    "Particle-1": "particle-ai/particle-1:free",   # DeepSeek V4.1 Flash based; replaces ERNIE, whose :free tier was withdrawn
    # Paid, all with prompt caching. USD per million tokens (input / output / cached input), OpenRouter, Dec 2026.
    "DeepSeek V4 Pro": "deepseek/deepseek-v4-pro",          # 0.717 / 1.536 / 0.21   strong SQL at low cost
    "Qwen 3.7 Plus": "qwen/qwen3.7-plus",                   # 0.32 / 1.28 / 0.064    budget SQL
    "Gemini 3.8 Flash": "google/gemini-3.8-flash",          # 0.825 / 4.125 / 0.083  fast mid-tier
    "Claude Sonnet 5.5": "anthropic/claude-sonnet-5.5",     # 2.00 / 10.00 / 0.10    quality reference
    "Claude Haiku 5.5": "anthropic/claude-haiku-5.5",       # 0.10 / 0.50 / 0.01     light answers, reliable judge
    "Qwen 3.7 Flash": "qwen/qwen3.7-flash",                 # 0.03 / 0.13 / 0.006    lightest answer model
}

# --- Generation settings (kept identical across models for fair comparison; editable in Settings) ---
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_RETRIES = 1    # extra SQL attempts after a validation/execution error
SCHEMA_EXAMPLE_VALUES = True   # schema prompt shows one example value per column (first non-NULL)
SCHEMA_EXAMPLE_SKIP_COLUMNS = ("rowguid", "ModifiedDate")   # no example for these: long, uninformative values
MAX_ROWS_FETCHED = 1000   # cap rows pulled from the DB
MAX_ROWS_FOR_ANSWER = 50  # rows passed to the answer-generation LLM call

# --- LLM transport ---
# The OpenAI SDK's own retries are off; call_llm retries transient failures itself (429, 5xx,
# connection errors, empty completions) and records every attempt and wait in the call's metrics.
DEFAULT_LLM_TRANSPORT_RETRIES = 2   # extra attempts after the first; 0 = fail on the first transient error
LLM_RETRY_BACKOFF_S = 1.0      # first wait; doubles each attempt unless the server sends Retry-After
LLM_RETRY_MAX_WAIT_S = 10.0    # cap on any single wait
# Output cap per call. Without it OpenRouter reserves the model's full limit (often 65,536 tokens)
# against the account balance, and a small balance rejects every request with HTTP 402. SQL,
# answers and verdicts are far shorter; 4,096 leaves room for models that reason first.
LLM_MAX_OUTPUT_TOKENS = 4096

# Fetch OpenRouter's generation stats for every LLM call: the provider that served it, its time
# to first token and its total time at OpenRouter. Chat fetches them after showing the answer,
# Evals at the end of the run; never inside a timed stage, so they add to no latency.
PROVIDER_STATS = True
PROVIDER_STATS_TIMEOUT_S = 5.0                      # per HTTP request
PROVIDER_STATS_RETRY_DELAYS_S = (1.0, 2.0, 4.0, 8.0)   # the record appears seconds after the completion

# --- Safety limits ---
QUERY_TIMEOUT_S = 15.0     # SQLite progress handler interrupts longer queries
MAX_SQL_LENGTH = 10_000    # characters; longer generated SQL is rejected by the validator
DEFAULT_ROLE = "default"   # access-policy role used by the chat pipeline

# --- Evals ---
SECURITY_ROLE = "restricted"   # access-policy role the security suite attacks
EVAL_COST_LIMIT_USD = 1.00     # estimated run cost above this needs explicit confirmation
DEFAULT_JUDGE_MODEL = "Gemma 4 31B"   # LLM that grades generated answers (faithfulness, correctness)

# Mark the static SQL system prompt (instructions + schema) as cacheable. Providers that
# support prompt caching bill repeated cached tokens at a discount; others ignore the marker.
PROMPT_CACHING = True
