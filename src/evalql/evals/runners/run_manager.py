"""Eval run folders: ``data/evals/runs/<run_id>/`` with config.json, results.jsonl, summary.json,
report.md and results.csv."""
from __future__ import annotations

import json
import secrets
import subprocess
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from evalql import settings
from evalql.config import (BASE_DIR, DB_PATH, EVAL_RUNS_DIR, GOLDEN_PATH, MAX_ROWS_FETCHED, MAX_SQL_LENGTH, PROMPT_CACHING,
                        QUERY_TIMEOUT_S, SCHEMA_EXAMPLE_VALUES, SECURITY_PATH)
from evalql.core.prompts import PROMPT_VERSION
from evalql.evals.datasets.loader import file_sha256
from evalql.evals.scorers.answer_judge import JUDGE_PROMPT_VERSION


@dataclass(frozen=True)
class EvalRun:
    run_id: str
    directory: Path
    _lock: threading.Lock = field(default_factory=threading.Lock, compare=False, repr=False)

    @property
    def results_path(self) -> Path:
        return self.directory / "results.jsonl"

    @property
    def config_path(self) -> Path:
        return self.directory / "config.json"

    @property
    def summary_path(self) -> Path:
        return self.directory / "summary.json"

    @property
    def report_path(self) -> Path:
        return self.directory / "report.md"

    @property
    def csv_path(self) -> Path:
        return self.directory / "results.csv"

    @property
    def targets_path(self) -> Path:
        """Budget targets this run is compared with (editable any time; not part of the results)."""
        return self.directory / "targets.json"

    def config(self) -> dict:
        return json.loads(self.config_path.read_text(encoding="utf-8"))

    def append_result(self, record: dict) -> None:
        """Append one JSON line; safe to call from several worker threads."""
        line = json.dumps(record, default=str, ensure_ascii=False) + "\n"
        with self._lock, self.results_path.open("a", encoding="utf-8") as handle:
            handle.write(line)

    def load_results(self) -> list[dict]:
        """Result records; when an item was redone on resume, its latest record wins."""
        if not self.results_path.exists():
            return []
        records: dict[str, dict] = {}
        for number, line in enumerate(self.results_path.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue   # a line cut short by an interrupted run is redone on resume
                records[record.get("key") or f"line-{number}"] = record
        return list(records.values())

    def rewrite_results(self, records: list[dict]) -> None:
        """Replace results.jsonl (atomically) with these records, e.g. after adding provider stats."""
        temporary = self.results_path.with_suffix(".jsonl.tmp")
        lines = "".join(json.dumps(record, default=str, ensure_ascii=False) + "\n" for record in records)
        with self._lock:
            temporary.write_text(lines, encoding="utf-8")
            temporary.replace(self.results_path)

    def completed_keys(self) -> set[str]:
        """Items that need no rerun. Items whose LLM call itself failed (e.g. a rate limit) are
        retried on resume, because that is an infrastructure failure, not the model's answer."""
        return {record["key"] for record in self.load_results()
                if "key" in record and record.get("error_stage") != "sql_generation"}

    def has_work_left(self) -> bool:
        """True when a resume would do something: the run never finished (no summary.json) or it
        holds items a resume reruns (crashed items have no key; failed LLM calls are retried)."""
        if not self.summary_path.exists():
            return True
        return any("key" not in record or record.get("error_stage") == "sql_generation"
                   for record in self.load_results())

    def write_json(self, path: Path, data: dict) -> None:
        path.write_text(json.dumps(data, indent=2, default=str, ensure_ascii=False), encoding="utf-8")


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=BASE_DIR, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def create_run(details: dict) -> EvalRun:
    """Create the run folder and record everything needed to reproduce the run."""
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
    directory = EVAL_RUNS_DIR / run_id
    directory.mkdir(parents=True)
    run = EvalRun(run_id, directory)
    current = settings.current()
    run.write_json(run.config_path, {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        **details,
        "prompt_versions": {"sql_generation": PROMPT_VERSION, "answer_generation": PROMPT_VERSION,
                            "answer_judge": JUDGE_PROMPT_VERSION},
        "database": {"path": str(DB_PATH), "sha256": file_sha256(DB_PATH)},
        "git_commit": _git_commit(),
        "settings": {"temperature": current.temperature, "max_retries": current.max_retries,
                     "transport_retries": current.transport_retries, "schema_example_values": SCHEMA_EXAMPLE_VALUES,
                     "max_rows_fetched": MAX_ROWS_FETCHED, "query_timeout_s": QUERY_TIMEOUT_S,
                     "max_sql_length": MAX_SQL_LENGTH, "prompt_caching": PROMPT_CACHING},
    })
    return run


def open_run(run_id: str) -> EvalRun:
    directory = EVAL_RUNS_DIR / run_id
    if not (directory / "config.json").exists():
        raise FileNotFoundError(f"No eval run {run_id!r} in {EVAL_RUNS_DIR}")
    return EvalRun(run_id, directory)


def outdated_inputs(config: dict) -> list[str]:
    """What a saved run used that differs from today's files: database, datasets, prompt version.

    Datasets are compared with the file the run read (built-in or uploaded); a deleted upload is
    not reported. The run's results stay as recorded; this only tells the reader they may no longer hold.
    """
    changed = []
    recorded_db = (config.get("database") or {}).get("sha256")
    if recorded_db and DB_PATH.exists() and recorded_db != file_sha256(DB_PATH):
        changed.append("database")
    builtin_paths = {"golden": GOLDEN_PATH, "security": SECURITY_PATH}
    for name, details in (config.get("datasets") or {}).items():
        details = details or {}
        path = Path(details["path"]) if details.get("path") else builtin_paths.get(name)
        recorded = details.get("sha256")
        if recorded and path is not None and path.exists() and recorded != file_sha256(path):
            changed.append(f"{name} set")
    recorded_prompt = (config.get("prompt_versions") or {}).get("sql_generation")
    if recorded_prompt and recorded_prompt != "unknown" and recorded_prompt != PROMPT_VERSION:
        changed.append(f"prompt {recorded_prompt} (now {PROMPT_VERSION})")
    return changed


def list_runs() -> list[dict]:
    """Previous runs, newest first, with the facts needed to pick one."""
    if not EVAL_RUNS_DIR.exists():
        return []
    runs = []
    for directory in sorted(EVAL_RUNS_DIR.iterdir(), reverse=True):
        config_path = directory / "config.json"
        if not config_path.exists():
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        options = config.get("options", {})
        configs = [entry["label"] for entry in config["configs"]] if "configs" in config else list(config.get("models", {}))
        runs.append({"run_id": directory.name, "created_at": config.get("created_at"),
                     "dataset": options.get("dataset", "golden"), "configs": configs,
                     "has_summary": (directory / "summary.json").exists()})
    return runs
