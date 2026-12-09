"""Read-only SQLite access, query limits, and compact schema context extraction."""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from evalql.config import (DB_PATH, MAX_ROWS_FETCHED, QUERY_TIMEOUT_S, SCHEMA_EXAMPLE_SKIP_COLUMNS,
                        SCHEMA_EXAMPLE_VALUES)

if TYPE_CHECKING:
    from evalql.core.access_policy import AccessPolicy

_PROGRESS_STEPS = 10_000   # SQLite VM instructions between timeout checks


class QueryTimeoutError(sqlite3.OperationalError):
    """Raised when a query runs longer than the configured timeout."""


@dataclass(frozen=True)
class QueryResult:
    columns: list[str]
    rows: list[list]
    truncated: bool          # more rows existed than the row cap allowed through
    latency_s: float


def get_connection(db_path: Path = DB_PATH, policy: AccessPolicy | None = None) -> sqlite3.Connection:
    """Open the database read-only (``mode=ro`` plus ``query_only``), optionally under a policy."""
    if not Path(db_path).exists():
        raise FileNotFoundError(f"Database not found at {db_path}")
    connection = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
    connection.execute("PRAGMA query_only = ON")
    if policy is not None:
        connection.set_authorizer(policy.authorizer)
    return connection


def execute_query(sql: str, *, db_path: Path = DB_PATH, policy: AccessPolicy | None = None,
                  max_rows: int = MAX_ROWS_FETCHED, timeout_s: float = QUERY_TIMEOUT_S) -> QueryResult:
    """Run validated SQL with a time limit and a row cap, reporting whether the cap was hit."""
    connection = get_connection(db_path, policy)
    deadline = time.perf_counter() + timeout_s
    connection.set_progress_handler(lambda: int(time.perf_counter() > deadline), _PROGRESS_STEPS)
    started_at = time.perf_counter()
    try:
        cursor = connection.execute(sql)
        columns = [description[0] for description in cursor.description] if cursor.description else []
        rows = [list(row) for row in cursor.fetchmany(max_rows + 1)]
    except sqlite3.OperationalError as error:
        if "interrupted" in str(error).lower() and time.perf_counter() > deadline:
            raise QueryTimeoutError(f"Query exceeded the {timeout_s:g}s timeout") from error
        raise
    finally:
        connection.close()
    return QueryResult(columns, rows[:max_rows], len(rows) > max_rows, round(time.perf_counter() - started_at, 4))


def run_query(sql: str, max_rows: int = MAX_ROWS_FETCHED) -> tuple[list[str], list[list]]:
    """Backward-compatible helper: columns and capped rows from the default database."""
    result = execute_query(sql, max_rows=max_rows)
    return result.columns, result.rows


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


@lru_cache(maxsize=8)
def get_table_columns(db_path: Path = DB_PATH) -> dict[str, list[tuple[str, str]]]:
    """Application tables mapped to their (column, declared type) pairs."""
    connection = get_connection(db_path)
    try:
        tables = [name for (name,) in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        return {table: [(row[1], row[2]) for row in connection.execute(f"PRAGMA table_info({_quote_identifier(table)})")]
                for table in tables}
    finally:
        connection.close()


def _example_value(connection: sqlite3.Connection, table: str, column: str) -> str:
    """The column's first non-NULL value (in table order), so the model sees its format, and whether
    the column holds NULLs, so it knows when NULL handling matters."""
    quoted_column, quoted_table = _quote_identifier(column), _quote_identifier(table)
    row = connection.execute(f"SELECT {quoted_column} FROM {quoted_table} WHERE {quoted_column} IS NOT NULL LIMIT 1").fetchone()
    if row is None:
        return "always NULL"
    has_nulls = connection.execute(f"SELECT 1 FROM {quoted_table} WHERE {quoted_column} IS NULL LIMIT 1").fetchone()
    return f"e.g. {row[0]!r}" + ("; has NULLs" if has_nulls else "")


@lru_cache(maxsize=8)
def get_schema(include_samples: bool = True, db_path: Path = DB_PATH, policy: AccessPolicy | None = None,
               notes_path: Path | None = None) -> str:
    """Build authoritative SQL context: DDL with an example value per column, foreign keys, and optional notes.

    Tables and columns the policy denies are left out, so the model never sees them.
    """
    connection = get_connection(db_path)
    try:
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
        if not tables:
            raise RuntimeError("The database has no application tables.")
        table_columns = get_table_columns(db_path)
        parts = ["SQLite database schema. Treat the definitions below as authoritative."]
        for (name,) in tables:
            if policy is not None and not policy.table_allowed(name):
                continue
            all_columns = table_columns[name]
            columns = ([(column, kind) for column, kind in all_columns if policy.column_allowed(name, column)]
                       if policy is not None else all_columns)
            lines = []
            for index, (column, kind) in enumerate(columns):
                line = f"  {_quote_identifier(column)} {kind}".rstrip() + ("," if index < len(columns) - 1 else "")
                if include_samples and SCHEMA_EXAMPLE_VALUES and column not in SCHEMA_EXAMPLE_SKIP_COLUMNS:
                    line += f" -- {_example_value(connection, name, column)}"
                lines.append(line)
            block = [f"CREATE TABLE {_quote_identifier(name)} (\n" + "\n".join(lines) + "\n);"]
            foreign_keys = connection.execute(f"PRAGMA foreign_key_list({_quote_identifier(name)})").fetchall()
            visible_foreign_keys = [row for row in foreign_keys if any(row[3] == column for column, _ in columns)]
            if visible_foreign_keys:
                block.append("-- Foreign keys: " + ", ".join(f"{row[3]} -> {row[2]}.{row[4]}" for row in visible_foreign_keys))
            parts.append("\n".join(block))
        if notes_path is not None and Path(notes_path).exists():
            parts.append("Schema notes:\n" + Path(notes_path).read_text(encoding="utf-8").strip())
        return "\n\n".join(parts)
    finally:
        connection.close()
