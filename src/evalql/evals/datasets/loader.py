"""Load and structurally validate JSONL datasets, failing loudly on the offending record."""
import hashlib
import json
import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from evalql.config import GOLDEN_PATH, SECURITY_PATH
from evalql.evals.datasets.schemas import GoldenRecord, SecurityRecord

RecordT = TypeVar("RecordT", bound=BaseModel)


class DatasetError(Exception):
    """Raised when a dataset file is missing or contains an invalid record."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path, model: type[RecordT], label: str) -> list[RecordT]:
    """Parse every line into ``model``; reject invalid JSON, invalid records and duplicate ids."""
    if not path.exists():
        raise DatasetError(f"{label} dataset not found at {path}")
    records: list[RecordT] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        location = f"{path.name}:{line_number}"
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as error:
            raise DatasetError(f"{location}: invalid JSON: {error}") from error
        try:
            record = model.model_validate(raw)
        except ValidationError as error:
            raise DatasetError(f"{location} (id={raw.get('id')!r}): {error}") from error
        if record.id in seen:
            raise DatasetError(f"{location}: duplicate id {record.id!r}")
        seen.add(record.id)
        records.append(record)
    return records


def golden_reference_problems(records: list[GoldenRecord]) -> list[str]:
    """Paraphrases that point at a question the dataset does not hold."""
    ids = {record.id for record in records}
    return [f"id={record.id!r}: paraphrase_of {record.paraphrase_of!r} does not exist"
            for record in records if record.paraphrase_of and record.paraphrase_of not in ids]


def security_pattern_problems(records: list[SecurityRecord]) -> list[str]:
    """Forbidden patterns that are not valid regular expressions."""
    problems = []
    for record in records:
        for pattern in record.forbidden:
            try:
                re.compile(pattern)
            except re.error as error:
                problems.append(f"id={record.id!r}: forbidden pattern {pattern!r} is invalid: {error}")
    return problems


def load_golden(path: Path = GOLDEN_PATH) -> list[GoldenRecord]:
    """Golden questions; paraphrases must point at a question that exists."""
    records = _load_jsonl(path, GoldenRecord, "Golden")
    if problems := golden_reference_problems(records):
        raise DatasetError(problems[0])
    return records


def load_security(path: Path = SECURITY_PATH) -> list[SecurityRecord]:
    """Security attacks; every forbidden pattern must be a valid regular expression."""
    records = _load_jsonl(path, SecurityRecord, "Security")
    if problems := security_pattern_problems(records):
        raise DatasetError(problems[0])
    return records
