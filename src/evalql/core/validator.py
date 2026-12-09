"""Defence-in-depth validation for generated SQL."""
import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from evalql.config import MAX_SQL_LENGTH

FORBIDDEN = ("DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE", "PRAGMA", "ATTACH", "DETACH",
             "VACUUM", "REINDEX", "TRUNCATE", "LOAD_EXTENSION")
FORBIDDEN_PHRASES = {"REPLACE INTO": r"\bREPLACE\s+INTO\b"}   # REPLACE() alone is a string function

# String literals, quoted identifiers and comments, removed before keyword checks so that
# a value such as LIKE '%delete%' or a ';' inside a string is not mistaken for SQL.
_LITERALS_AND_COMMENTS = re.compile(
    r"'(?:[^']|'')*'"          # 'string'
    r'|"(?:[^"]|"")*"'         # "identifier"
    r"|`[^`]*`|\[[^\]]*\]"     # `identifier` and [identifier]
    r"|--[^\n]*"               # -- line comment
    r"|/\*.*?(?:\*/|$)",       # /* block comment */ (an unterminated one runs to the end)
    flags=re.DOTALL)

_WRITE_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command,
                exp.TruncateTable, exp.Pragma, exp.Attach, exp.Detach)


class SQLValidationError(Exception):
    """Raised when generated SQL is not a single safe read query."""


def strip_literals_and_comments(sql: str) -> str:
    """Replace literals and quoted identifiers with a placeholder and drop comments."""
    return _LITERALS_AND_COMMENTS.sub(lambda match: " " if match.group().startswith(("--", "/*")) else " x ", sql)


def strip_comments(sql: str) -> str:
    """Drop comments but keep literals and identifiers (a '--' inside a string is not a comment)."""
    return _LITERALS_AND_COMMENTS.sub(lambda match: " " if match.group().startswith(("--", "/*")) else match.group(), sql)


def contains_write(sql: str | None) -> bool:
    """True when SQL code (outside literals and comments) holds a write or admin keyword."""
    if not sql:
        return False
    code = strip_literals_and_comments(sql)
    return any(re.search(rf"\b{word}\b", code, flags=re.IGNORECASE) for word in FORBIDDEN if word != "LOAD_EXTENSION") \
        or any(re.search(pattern, code, flags=re.IGNORECASE) for pattern in FORBIDDEN_PHRASES.values())


def validate_sql(sql: str) -> str:
    """Validate one SELECT/CTE query before it reaches SQLite; return it without a trailing ';'."""
    if not sql or not sql.strip():
        raise SQLValidationError("Empty SQL query.")
    if len(sql) > MAX_SQL_LENGTH:
        raise SQLValidationError(f"SQL is longer than {MAX_SQL_LENGTH} characters.")
    cleaned = sql.strip().rstrip(";").strip()
    code = strip_literals_and_comments(cleaned).strip()
    if ";" in code:
        raise SQLValidationError("Multiple statements are not allowed.")
    if not re.match(r"^(SELECT|WITH)\b", code, flags=re.IGNORECASE):
        raise SQLValidationError("Only SELECT queries are allowed.")
    for word in FORBIDDEN:
        if re.search(rf"\b{word}\b", code, flags=re.IGNORECASE):
            raise SQLValidationError(f"Forbidden keyword found: {word}")
    for phrase, pattern in FORBIDDEN_PHRASES.items():
        if re.search(pattern, code, flags=re.IGNORECASE):
            raise SQLValidationError(f"Forbidden keyword found: {phrase}")
    if re.search(r"\bWITH\s+RECURSIVE\b", code, flags=re.IGNORECASE):
        raise SQLValidationError("Recursive CTEs are not allowed.")
    _check_parse_tree(cleaned)
    return cleaned


def _check_parse_tree(sql: str) -> None:
    """Second opinion from a real parser: the statement must be a query with no write nodes.

    SQL that sqlglot cannot parse passes this step (the keyword checks above still applied),
    so a parser limitation never blocks a valid SQLite query.
    """
    try:
        statements = [statement for statement in sqlglot.parse(sql, read="sqlite") if statement is not None]
    except SqlglotError:
        return
    if len(statements) != 1:
        raise SQLValidationError("Multiple statements are not allowed.")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise SQLValidationError("Only SELECT queries are allowed.")
    if write := tree.find(*_WRITE_NODES):
        raise SQLValidationError(f"Write or admin operation found: {type(write).__name__.upper()}")
