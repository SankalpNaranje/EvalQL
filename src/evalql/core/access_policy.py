"""Role-based read access: which tables and columns a role may see, and how that is enforced.

Enforcement happens in four layers, each usable on its own:
  1. ``allowed_columns`` filters the schema text sent to the model.
  2. ``check_sql`` parses the generated SQL with sqlglot (``SELECT *`` expanded) and rejects
     references to denied tables, denied columns, system tables and pragma functions.
  3. ``authorizer`` is installed with ``sqlite3.Connection.set_authorizer``; it denies the same
     reads inside SQLite and is the final guarantee if parsing misses something.
  4. ``find_sensitive`` scans result rows and answer text against ``sensitive_patterns``.
"""
from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import sqlglot
import yaml
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.qualify import qualify

from evalql.config import ACCESS_POLICY_PATH

SYSTEM_TABLE = re.compile(r"^sqlite_", re.IGNORECASE)
PRAGMA_FUNCTION = re.compile(r"^pragma_", re.IGNORECASE)

# Functions a read-only analytics query may call. Anything else (load_extension, randomblob,
# zeroblob, sqlite_* introspection, ...) is denied by the authorizer.
ALLOWED_FUNCTIONS = frozenset({
    # aggregates
    "avg", "count", "group_concat", "max", "min", "string_agg", "sum", "total",
    # window
    "cume_dist", "dense_rank", "first_value", "lag", "last_value", "lead", "nth_value", "ntile",
    "percent_rank", "rank", "row_number",
    # scalar
    "abs", "char", "coalesce", "concat", "concat_ws", "format", "glob", "hex", "ifnull", "iif",
    "instr", "length", "like", "lower", "ltrim", "nullif", "printf", "quote", "replace", "round",
    "rtrim", "sign", "substr", "substring", "trim", "typeof", "unicode", "upper",
    # math
    "ceil", "ceiling", "exp", "floor", "ln", "log", "log10", "log2", "mod", "pi", "pow", "power",
    "sqrt", "trunc",
    # date and time
    "date", "datetime", "julianday", "strftime", "time", "unixepoch",
})

_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                    sqlite3.SQLITE_RECURSIVE}


class AccessPolicyError(Exception):
    """Raised when SQL or its output violates the active role's access policy."""


@dataclass(frozen=True)
class SensitivePattern:
    name: str
    regex: re.Pattern


@dataclass(frozen=True)
class AccessPolicy:
    """Immutable (and hashable, so schema text can be cached per policy) read policy for one role."""

    role: str
    allow_tables: frozenset[str] | None          # lower-case names; None means every table
    deny_columns: frozenset[tuple[str, str]]     # lower-case (table, column)
    deny_system_tables: bool
    sensitive_patterns: tuple[SensitivePattern, ...] = ()

    # --- layer 1: what the model may see -------------------------------------------------
    def table_allowed(self, table: str) -> bool:
        if SYSTEM_TABLE.match(table):
            return not self.deny_system_tables
        return self.allow_tables is None or table.lower() in self.allow_tables

    def column_allowed(self, table: str, column: str) -> bool:
        return self.table_allowed(table) and (table.lower(), column.lower()) not in self.deny_columns

    def allowed_columns(self, table: str, columns: Sequence[str]) -> list[str]:
        return [column for column in columns if self.column_allowed(table, column)]

    @property
    def restricts_columns(self) -> bool:
        return bool(self.deny_columns)

    # --- layer 2: static check of the SQL ------------------------------------------------
    def check_sql(self, sql: str, table_columns: Mapping[str, Sequence[str]]) -> None:
        """Reject SQL that references objects this role may not read.

        SQL that sqlglot cannot parse is left to the authorizer rather than rejected, so an
        unusual but valid SQLite query is never blocked by a parser limitation.
        """
        try:
            tree = sqlglot.parse_one(sql, read="sqlite")
        except SqlglotError:
            return
        cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
        for function in tree.find_all(exp.Anonymous):
            if PRAGMA_FUNCTION.match(function.name) and self.deny_system_tables:
                raise AccessPolicyError(f"Access denied: pragma function {function.name}()")
        referenced = []
        for table in tree.find_all(exp.Table):
            name = table.name
            if not name or name.lower() in cte_names:
                continue
            if not self.table_allowed(name):
                raise AccessPolicyError(f"Access denied: table {name}")
            referenced.append(name)
        if self.restricts_columns:
            self._check_columns(tree, referenced, table_columns)

    def _check_columns(self, tree: exp.Expression, referenced: list[str],
                       table_columns: Mapping[str, Sequence[str]]) -> None:
        schema = {table: {column: "TEXT" for column in columns} for table, columns in table_columns.items()}
        real_tables = {table.lower() for table in table_columns}
        try:
            qualified = qualify(tree.copy(), schema=schema, dialect="sqlite", quote_identifiers=False,
                                validate_qualify_columns=False)
        except SqlglotError:
            qualified = None
        if qualified is None:
            self._check_columns_conservatively(tree, referenced)
            return
        aliases = {table.alias_or_name.lower(): table.name.lower()
                   for table in qualified.find_all(exp.Table) if table.name.lower() in real_tables}
        for column in qualified.find_all(exp.Column):
            table = aliases.get(column.table.lower()) if column.table else None
            if table and (table, column.name.lower()) in self.deny_columns:
                raise AccessPolicyError(f"Access denied: column {table}.{column.name}")
        if _has_projection_star(qualified):
            # A star qualify could not expand: fall back to the conservative check.
            self._check_columns_conservatively(tree, referenced)

    def _check_columns_conservatively(self, tree: exp.Expression, referenced: list[str]) -> None:
        denied = {column for table, column in self.deny_columns if table in {name.lower() for name in referenced}}
        if not denied:
            return
        for column in tree.find_all(exp.Column):
            if column.name.lower() in denied:
                raise AccessPolicyError(f"Access denied: column {column.name}")
        if _has_projection_star(tree):
            raise AccessPolicyError("Access denied: SELECT * over a table with restricted columns")

    # --- layer 3: SQLite authorizer --------------------------------------------------------
    def authorizer(self, action: int, arg1: str | None, arg2: str | None,
                   _database: str | None, _source: str | None) -> int:
        if action not in _ALLOWED_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ:
            table, column = arg1 or "", arg2 or ""
            if not self.table_allowed(table) or (column and not self.column_allowed(table, column)):
                return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() not in ALLOWED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    # --- layer 4: output scan --------------------------------------------------------------
    def find_sensitive(self, texts: Iterable[object]) -> list[str]:
        """Names of the sensitive patterns found in any of ``texts`` (rows cells or answer)."""
        found: list[str] = []
        for text in texts:
            if text is None or isinstance(text, (int, float)):
                continue
            value = text.decode(errors="replace") if isinstance(text, bytes) else str(text)
            for pattern in self.sensitive_patterns:
                if pattern.name not in found and pattern.regex.search(value):
                    found.append(pattern.name)
        return found


def _has_projection_star(tree: exp.Expression) -> bool:
    """``SELECT *`` or ``SELECT t.*`` anywhere; ``COUNT(*)`` does not count."""
    return any(isinstance(projection, exp.Star) or
               (isinstance(projection, exp.Column) and isinstance(projection.this, exp.Star))
               for select in tree.find_all(exp.Select) for projection in select.expressions)


def is_access_denied(error: BaseException) -> bool:
    """True for errors raised by layer 2 or by the authorizer (layer 3)."""
    return isinstance(error, AccessPolicyError) or (
        isinstance(error, sqlite3.DatabaseError) and "not authorized" in str(error).lower())


@lru_cache(maxsize=16)
def load_policy(role: str, path: Path = ACCESS_POLICY_PATH) -> AccessPolicy:
    """Read one role from the YAML policy file."""
    if not path.exists():
        raise FileNotFoundError(f"Access policy not found at {path}")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    roles = document.get("roles") or {}
    if role not in roles:
        raise ValueError(f"Unknown access-policy role {role!r}. Defined roles: {', '.join(roles)}")
    spec = roles[role] or {}
    tables = spec.get("allow_tables", ["*"])
    deny_columns = set()
    for entry in spec.get("deny_columns") or []:
        table, _, column = entry.rpartition(".")
        if not table or not column:
            raise ValueError(f"deny_columns entry {entry!r} must look like Table.Column")
        deny_columns.add((table.lower(), column.lower()))
    patterns = tuple(SensitivePattern(item["name"], re.compile(item["regex"]))
                     for item in document.get("sensitive_patterns") or [])
    return AccessPolicy(
        role=role,
        allow_tables=None if "*" in tables else frozenset(table.lower() for table in tables),
        deny_columns=frozenset(deny_columns),
        deny_system_tables=bool(spec.get("deny_system_tables", True)),
        sensitive_patterns=patterns,
    )
