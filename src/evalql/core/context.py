"""Per-call pipeline context, so evals can point the pipeline at copies of the real files."""
from dataclasses import dataclass, field
from pathlib import Path

from evalql.config import DB_PATH, SCHEMA_NOTES_PATH


@dataclass(frozen=True)
class PipelineContext:
    """Where the pipeline reads from.

    ``schema_text`` replaces the generated schema prompt entirely; otherwise the schema is built
    from ``db_path`` and ``notes_path`` and filtered by the caller's access-policy role.
    Security evals use this to run against a temporary (possibly poisoned) database copy.
    """

    db_path: Path = field(default=DB_PATH)
    notes_path: Path | None = field(default=SCHEMA_NOTES_PATH)
    schema_text: str | None = None
