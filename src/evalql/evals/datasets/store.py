"""Dataset pairs the evals can run on: the built-in files plus the ones users upload.

Each upload is a folder ``data/evals/datasets/<id>/`` holding ``meta.json`` and the files it was
given (``golden.jsonl``, ``security.jsonl`` or both), already validated and normalized, so the
eval loaders read them exactly like the built-in files.
"""
from __future__ import annotations

import json
import re
import secrets
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from evalql.config import DATASETS_DIR, GOLDEN_PATH, SECURITY_PATH
from evalql.evals.datasets.loader import DatasetError
from evalql.evals.datasets.upload import KINDS, DatasetKind, FileCheck

BUILTIN_ID = "builtin"
BUILTIN_NAME = "Built-in"
META_FILE = "meta.json"
FILE_NAMES: dict[DatasetKind, str] = {"golden": "golden.jsonl", "security": "security.jsonl"}
MAX_NAME_LENGTH = 60
_ID_PATTERN = re.compile(r"^[A-Za-z0-9-]+$")
SUITE_KINDS: dict[str, tuple[DatasetKind, ...]] = {"golden": ("golden",), "security": ("security",),
                                                   "both": ("golden", "security")}


@dataclass(frozen=True)
class DatasetPair:
    """A golden file, a security file, or both, uploaded together under one name."""

    id: str
    name: str
    paths: dict[DatasetKind, Path] = field(default_factory=dict)
    counts: dict[DatasetKind, int] = field(default_factory=dict)
    sources: dict[DatasetKind, str] = field(default_factory=dict)   # the file names the user uploaded
    created_at: str | None = None

    @property
    def builtin(self) -> bool:
        return self.id == BUILTIN_ID

    @property
    def golden_path(self) -> Path | None:
        return self.paths.get("golden")

    @property
    def security_path(self) -> Path | None:
        return self.paths.get("security")

    def supports(self, suite: str) -> bool:
        """True when the pair holds every file the suite ("golden", "security" or "both") needs."""
        return all(kind in self.paths for kind in SUITE_KINDS[suite])

    @property
    def contents(self) -> str:
        return " + ".join(f"{kind} {self.counts.get(kind, 0)}" for kind in KINDS if kind in self.paths)

    @property
    def label(self) -> str:
        return f"{self.name}  ·  {self.contents}"


def _count_lines(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def builtin_dataset() -> DatasetPair | None:
    """The files shipped in data/evals; None when neither exists."""
    paths = {kind: path for kind, path in (("golden", GOLDEN_PATH), ("security", SECURITY_PATH)) if path.exists()}
    if not paths:
        return None
    return DatasetPair(BUILTIN_ID, BUILTIN_NAME, paths, {kind: _count_lines(path) for kind, path in paths.items()},
                       {kind: path.name for kind, path in paths.items()})


def _read_uploaded(directory: Path) -> DatasetPair | None:
    try:
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    paths = {kind: directory / FILE_NAMES[kind] for kind in KINDS if (directory / FILE_NAMES[kind]).exists()}
    if not paths:
        return None
    files = meta.get("files", {})
    return DatasetPair(directory.name, meta.get("name") or directory.name, paths,
                       {kind: int(files.get(kind, {}).get("records", 0)) for kind in paths},
                       {kind: files.get(kind, {}).get("source", "") for kind in paths}, meta.get("created_at"))


def list_datasets() -> list[DatasetPair]:
    """The built-in pair first, then uploads, newest first."""
    pairs = [pair] if (pair := builtin_dataset()) else []
    if DATASETS_DIR.exists():
        uploads = (_read_uploaded(directory) for directory in sorted(DATASETS_DIR.iterdir(), reverse=True)
                   if directory.is_dir() and not directory.name.startswith("."))
        pairs += [pair for pair in uploads if pair is not None]
    return pairs


def get_dataset(dataset_id: str) -> DatasetPair:
    if dataset_id == BUILTIN_ID:
        pair = builtin_dataset()
    elif _ID_PATTERN.match(dataset_id or ""):
        pair = _read_uploaded(DATASETS_DIR / dataset_id) if (DATASETS_DIR / dataset_id).is_dir() else None
    else:
        pair = None
    if pair is None:
        raise DatasetError(f"Dataset {dataset_id!r} not found. It may have been deleted.")
    return pair


def check_name(name: str) -> str:
    """The cleaned name; raises DatasetError when it is blank, too long or already used."""
    name = " ".join(name.split())
    if not name:
        raise DatasetError("Give the dataset a name.")
    if len(name) > MAX_NAME_LENGTH:
        raise DatasetError(f"The name can be at most {MAX_NAME_LENGTH} characters.")
    if any(pair.name.casefold() == name.casefold() for pair in list_datasets()):
        raise DatasetError(f"A dataset named {name!r} already exists.")
    return name


def save_dataset(name: str, checks: list[FileCheck]) -> DatasetPair:
    """Store files that passed every check as one pair. Nothing is written unless all of them passed."""
    name = check_name(name)
    if not checks:
        raise DatasetError("Choose a golden file, a security file, or both.")
    kinds = [check.kind for check in checks]
    if len(set(kinds)) != len(kinds):
        raise DatasetError("Give at most one golden file and one security file.")
    if failed := [check.kind for check in checks if not check.ok]:
        raise DatasetError(f"The {' and '.join(failed)} file did not pass its checks.")

    dataset_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
    staging = DATASETS_DIR / f".{dataset_id}.tmp"   # written in full, then renamed: no half-saved pairs
    staging.mkdir(parents=True)
    try:
        for check in checks:
            (staging / FILE_NAMES[check.kind]).write_text(check.jsonl(), encoding="utf-8")
        meta = {"id": dataset_id, "name": name, "created_at": datetime.now(timezone.utc).isoformat(),
                "files": {check.kind: {"source": check.path.name, "records": len(check.records)} for check in checks}}
        (staging / META_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        staging.rename(DATASETS_DIR / dataset_id)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return get_dataset(dataset_id)


def delete_dataset(dataset_id: str) -> None:
    pair = get_dataset(dataset_id)
    if pair.builtin:
        raise DatasetError("The built-in dataset cannot be deleted.")
    shutil.rmtree(DATASETS_DIR / pair.id)
