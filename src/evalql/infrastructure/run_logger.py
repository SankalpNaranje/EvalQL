"""Append chat results to the future evaluation-data source."""
import json

from evalql.config import LOG_PATH


def log_run(result: dict) -> None:
    """Record a run without duplicating the large, constant schema prompt."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {key: value for key, value in result.items() if key != "schema"}
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
