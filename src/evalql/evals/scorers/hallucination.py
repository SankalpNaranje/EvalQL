"""Schema hallucination: predicted SQL that references a table or column not in the schema."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import sqlglot
from sqlglot import exp
from sqlglot.errors import OptimizeError, SqlglotError
from sqlglot.optimizer.qualify import qualify

_UNRESOLVED_COLUMN = re.compile(r"Column '([^']+)' could not be resolved", re.IGNORECASE)
_SQLITE_MISSING = re.compile(r"no such (table|column): (\S+)", re.IGNORECASE)


def schema_hallucinations(sql: str | None, table_columns: Mapping[str, Sequence[str]],
                          execution_error: str | None = None) -> list[str]:
    """Unknown identifiers as ``table:<name>`` / ``column:<name>``.

    Tables are checked against the real table list (CTE names excluded); columns are resolved
    by sqlglot's qualifier against the schema (sqlite_master contents). SQLite's own
    "no such table/column" errors are included as a fallback for SQL sqlglot cannot parse.
    """
    found: list[str] = []
    if execution_error:
        found += [f"{kind.lower()}:{name.strip(chr(34))}" for kind, name in _SQLITE_MISSING.findall(execution_error)]
    if not sql:
        return found
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except SqlglotError:
        return found
    known_tables = {table.lower() for table in table_columns}
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if name and not isinstance(table.this, exp.Anonymous) and name not in known_tables | cte_names:
            found.append(f"table:{table.name}")
    if not any(item.startswith("table:") for item in found):
        schema = {table: {column: "TEXT" for column in columns} for table, columns in table_columns.items()}
        try:
            qualify(tree.copy(), schema=schema, dialect="sqlite", quote_identifiers=False)
        except OptimizeError as error:
            found += [f"column:{name}" for name in _UNRESOLVED_COLUMN.findall(str(error))]
        except (SqlglotError, KeyError, ValueError):
            pass
    return list(dict.fromkeys(found))
