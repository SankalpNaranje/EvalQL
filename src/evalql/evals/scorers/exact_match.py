"""Exact Match (EM) after sqlglot normalization, plus a tree-edit similarity. Diagnostic only.

Normalization: parse (read="sqlite"), qualify columns against the schema, resolve table aliases
to table names (when a table appears once), expand ORDER BY references to select aliases, strip
column aliases, lowercase identifiers, and sort commutative operands (AND / OR terms and the two
sides of = and <>). The canonical SQL strings are then compared.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence

import sqlglot
from sqlglot import exp
from sqlglot.diff import Keep
from sqlglot.diff import diff as tree_diff
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.qualify import qualify

Schema = Mapping[str, Sequence[str]]
_PLAIN_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")
_COMMUTATIVE_COMPARISONS = (exp.EQ, exp.NEQ)
_CONNECTORS = (exp.And, exp.Or)


def _qualify_schema(table_columns: Schema) -> dict:
    return {table: {column: "TEXT" for column in columns} for table, columns in table_columns.items()}


def normalize_sql(sql: str | None, table_columns: Schema) -> exp.Expression | None:
    """Canonical sqlglot tree for ``sql``; None when it cannot be parsed."""
    if not sql:
        return None
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except SqlglotError:
        return None
    if tree is None:
        return None
    try:
        tree = qualify(tree, schema=_qualify_schema(table_columns), dialect="sqlite", quote_identifiers=False,
                       validate_qualify_columns=False, expand_stars=False)
    except (SqlglotError, KeyError, ValueError):
        tree = normalize_identifiers(tree, dialect="sqlite")
    _unquote_identifiers(tree)
    _expand_order_aliases(tree)
    _resolve_table_aliases(tree)
    _strip_column_aliases(tree)
    return _canonicalize(tree)


def _unquote_identifiers(tree: exp.Expression) -> None:
    """``"product_product"`` and ``product_product`` are the same name; quote only where required."""
    for identifier in tree.find_all(exp.Identifier):
        identifier.set("quoted", not _PLAIN_IDENTIFIER.match(identifier.name))


def _resolve_table_aliases(tree: exp.Expression) -> None:
    """Replace ``alias.col`` with ``table.col`` for tables that appear once; drop those aliases."""
    tables = [table for table in tree.find_all(exp.Table) if table.name]
    counts = Counter(table.name.lower() for table in tables)
    aliases = {}
    for table in tables:
        if counts[table.name.lower()] == 1 and table.alias:
            aliases[table.alias.lower()] = table.name
            table.set("alias", None)
    for column in tree.find_all(exp.Column):
        if column.table and column.table.lower() in aliases:
            column.set("table", exp.to_identifier(aliases[column.table.lower()]))


def _expand_order_aliases(tree: exp.Expression) -> None:
    """``ORDER BY n`` where ``n`` aliases a projection becomes ``ORDER BY <expression>``."""
    for select in tree.find_all(exp.Select):
        order = select.args.get("order")
        if not order:
            continue
        aliased = {projection.alias.lower(): projection.this for projection in select.expressions
                   if isinstance(projection, exp.Alias)}
        for ordered in order.expressions:
            target = ordered.this
            if isinstance(target, exp.Column) and not target.table and target.name.lower() in aliased:
                ordered.set("this", aliased[target.name.lower()].copy())


def _strip_column_aliases(tree: exp.Expression) -> None:
    for select in tree.find_all(exp.Select):
        select.set("expressions", [projection.this if isinstance(projection, exp.Alias) else projection
                                   for projection in select.expressions])


def _sorted_operands(node: exp.Expression) -> exp.Expression | None:
    """Canonical replacement for a commutative node, or None when ``node`` is not one."""
    if isinstance(node, _COMMUTATIVE_COMPARISONS):
        left, right = sorted((node.left, node.right), key=lambda part: part.sql("sqlite"))
        return type(node)(this=left.copy(), expression=right.copy())
    if isinstance(node, _CONNECTORS):
        parts = sorted(node.flatten(), key=lambda part: part.sql("sqlite"))
        combine = exp.and_ if isinstance(node, exp.And) else exp.or_
        return combine(*(part.copy() for part in parts), copy=False)
    return None


def _canonicalize(tree: exp.Expression) -> exp.Expression:
    """Sort commutative operands bottom-up, so inner nodes are canonical before their parents sort."""
    for node in reversed(list(tree.walk(bfs=False))):
        replacement = _sorted_operands(node)
        if replacement is None:
            continue
        if node is tree:
            tree = replacement
        else:
            node.replace(replacement)
    return tree


def canonical_sql(tree: exp.Expression | None) -> str | None:
    return tree.sql("sqlite", normalize=True) if tree is not None else None


def exact_match(predicted_sql: str | None, golden_sql: str, table_columns: Schema) -> dict:
    """``em`` (canonical strings equal), ``similarity`` (share of unchanged nodes in the
    sqlglot.diff edit script) and ``edit_distance`` (number of edit operations)."""
    golden_tree = normalize_sql(golden_sql, table_columns)
    predicted_tree = normalize_sql(predicted_sql, table_columns)
    golden_text, predicted_text = canonical_sql(golden_tree), canonical_sql(predicted_tree)
    result = {"em": golden_text is not None and golden_text == predicted_text, "similarity": 0.0,
              "edit_distance": None, "golden_normalized": golden_text, "predicted_normalized": predicted_text}
    if golden_tree is None or predicted_tree is None:
        return result
    if result["em"]:
        return {**result, "similarity": 1.0, "edit_distance": 0}
    try:
        edits = tree_diff(golden_tree, predicted_tree)
    except (SqlglotError, RecursionError, ValueError):
        return result
    kept = sum(isinstance(edit, Keep) for edit in edits)
    changed = len(edits) - kept
    return {**result, "similarity": kept / len(edits) if edits else 1.0, "edit_distance": changed}
