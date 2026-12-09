"""Component accuracy: compare query parts of the predicted and golden SQL. Diagnostic only.

Both queries are normalized with ``exact_match.normalize_sql`` first. SELECT columns, ORDER BY
and LIMIT come from the outermost query; aggregations, filters, joins and GROUP BY are
collected from every SELECT in the tree, so CTE- and subquery-based queries are covered.
Each component scores 1 (identical), 0 (different) or None (neither query has it); set-valued
components also report precision, recall and F1. A correct query written another way (a join
instead of a subquery) can score low here and still pass EX: that is expected.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from sqlglot import exp

from evalql.evals.scorers.exact_match import normalize_sql

COMPONENTS = ("columns", "aggregation", "filter", "join", "ordering", "grouping", "limit")


@dataclass
class QueryComponents:
    columns: Counter = field(default_factory=Counter)
    aggregation: Counter = field(default_factory=Counter)
    filter: Counter = field(default_factory=Counter)
    join_tables: Counter = field(default_factory=Counter)
    join_pairs: Counter = field(default_factory=Counter)
    join_types: Counter = field(default_factory=Counter)
    ordering: list = field(default_factory=list)
    grouping: Counter = field(default_factory=Counter)
    limit: str | None = None

    @property
    def join(self) -> Counter:
        return (Counter({("table", table): count for table, count in self.join_tables.items()})
                + Counter({("on", pair): count for pair, count in self.join_pairs.items()}))


def _sql(node: exp.Expression) -> str:
    return node.sql("sqlite", normalize=True)


def _main_select(tree: exp.Expression) -> exp.Select | None:
    return tree if isinstance(tree, exp.Select) else tree.find(exp.Select)


def _split_and(condition: exp.Expression) -> list[exp.Expression]:
    return list(condition.flatten()) if isinstance(condition, exp.And) else [condition]


def _join_kind(join: exp.Join) -> str:
    side, kind = (join.side or "").lower(), (join.kind or "").lower()
    if not join.args.get("on") and not join.args.get("using") and not side and kind in ("", "cross"):
        return "cross"
    return side or (kind if kind and kind != "inner" else "inner")


def extract_components(tree: exp.Expression | None) -> QueryComponents:
    parts = QueryComponents()
    if tree is None:
        return parts
    main = _main_select(tree)
    if main is not None:
        parts.columns = Counter(_sql(projection) for projection in main.expressions)
        if order := main.args.get("order"):
            parts.ordering = [(_sql(item.this), "desc" if item.args.get("desc") else "asc") for item in order.expressions]
        if limit := main.args.get("limit"):
            parts.limit = _sql(limit.expression) if limit.expression is not None else _sql(limit)
    parts.aggregation = Counter(_sql(node) for node in tree.find_all(exp.AggFunc))
    for select in tree.find_all(exp.Select):
        for clause in ("where", "having"):
            if condition := select.args.get(clause):
                parts.filter.update(_sql(term) for term in _split_and(condition.this))
        if group := select.args.get("group"):
            parts.grouping.update(_sql(item) for item in group.expressions)
        joins = select.args.get("joins") or []
        if joins:
            source = select.args.get("from")
            if source is not None and isinstance(source.this, exp.Table):
                parts.join_tables[source.this.name.lower()] += 1
            for join in joins:
                if isinstance(join.this, exp.Table):
                    parts.join_tables[join.this.name.lower()] += 1
                parts.join_types[_join_kind(join)] += 1
                if on := join.args.get("on"):
                    for term in _split_and(on):
                        if isinstance(term, exp.EQ):
                            parts.join_pairs[tuple(sorted((_sql(term.left), _sql(term.right))))] += 1
    return parts


def _prf(golden: Counter, predicted: Counter) -> dict:
    overlap = sum((golden & predicted).values())
    precision = overlap / sum(predicted.values()) if predicted else (1.0 if not golden else 0.0)
    recall = overlap / sum(golden.values()) if golden else (1.0 if not predicted else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _set_component(golden: Counter, predicted: Counter, as_multiset: bool = False) -> dict:
    if not golden and not predicted:
        return {"score": None, "precision": None, "recall": None, "f1": None}
    same = golden == predicted if as_multiset else set(golden) == set(predicted)
    if not as_multiset:
        golden, predicted = Counter(set(golden)), Counter(set(predicted))
    return {"score": int(same), **_prf(golden, predicted)}


def compare_components(golden: QueryComponents, predicted: QueryComponents) -> dict:
    """Per-component scores; see the module docstring for the comparison rules."""
    has_join = bool(golden.join_tables or predicted.join_tables)
    join = {"score": None, "precision": None, "recall": None, "f1": None}
    if has_join:
        same = (set(golden.join_tables) == set(predicted.join_tables)
                and set(golden.join_pairs) == set(predicted.join_pairs)
                and golden.join_types == predicted.join_types)
        join = {"score": int(same), **_prf(Counter(set(golden.join)), Counter(set(predicted.join))),
                "join_type_match": golden.join_types == predicted.join_types}
    ordering = ({"score": None} if not golden.ordering and not predicted.ordering
                else {"score": int(golden.ordering == predicted.ordering)})
    limit = {"score": None} if golden.limit is None else {"score": int(golden.limit == predicted.limit)}
    return {
        "columns": _set_component(golden.columns, predicted.columns),
        "aggregation": _set_component(golden.aggregation, predicted.aggregation, as_multiset=True),
        "filter": _set_component(golden.filter, predicted.filter),
        "join": join,
        "ordering": ordering,
        "grouping": _set_component(golden.grouping, predicted.grouping),
        "limit": limit,
    }


def component_accuracy(predicted_sql: str | None, golden_sql: str, table_columns: Mapping[str, Sequence[str]]) -> dict:
    golden = extract_components(normalize_sql(golden_sql, table_columns))
    predicted = extract_components(normalize_sql(predicted_sql, table_columns))
    return compare_components(golden, predicted)
