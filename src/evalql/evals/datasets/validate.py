"""Golden dataset quality checks: ``python -m evalql.evals.datasets.validate``."""
import re
import sqlite3
import sys
from collections import Counter
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from evalql.core.validator import SQLValidationError, validate_sql
from evalql.evals.datasets.loader import DatasetError, load_golden
from evalql.evals.datasets.schemas import DIFFICULTIES, GoldenRecord
from evalql.infrastructure.database import get_connection


@dataclass
class ValidationReport:
    errors: dict[str, list[str]] = field(default_factory=dict)
    warnings: dict[str, list[str]] = field(default_factory=dict)
    difficulty_counts: Counter = field(default_factory=Counter)
    category_counts: Counter = field(default_factory=Counter)
    unanswerable: int = 0
    paraphrases: int = 0


DATE_FUNCTION = re.compile(r"\b(julianday|strftime|date|datetime)\s*\(", re.IGNORECASE)


def suggest_difficulty(sql: str) -> str:
    """Label the shape of a query using the difficulty definitions in the eval spec.

    extra_hard: window functions, nested subqueries, multi-step CTEs, ratios over joined aggregates.
    hard: two or more joins, any subquery or CTE, multiple aggregates, date functions.
    medium: GROUP BY / HAVING / ORDER BY + LIMIT, or exactly one join.
    """
    tree = sqlglot.parse_one(sql, read="sqlite")
    selects = list(tree.find_all(exp.Select))
    ctes = len(list(tree.find_all(exp.CTE)))
    joins = len(list(tree.find_all(exp.Join)))
    aggregates = len(list(tree.find_all(exp.AggFunc)))
    nested = max(_select_depth(select) for select in selects) >= 2
    multi_step = ctes >= 2 or (ctes >= 1 and len(selects) >= 3)
    joined_ratio = joins >= 1 and any(division.find(exp.AggFunc) for division in tree.find_all(exp.Div))
    if tree.find(exp.Window) or nested or multi_step or joined_ratio:
        return "extra_hard"
    if joins >= 2 or len(selects) > 1 or aggregates >= 2 or DATE_FUNCTION.search(sql):
        return "hard"
    grouped = tree.find(exp.Group) is not None or tree.find(exp.Having) is not None
    ranked = tree.find(exp.Order) is not None and tree.find(exp.Limit) is not None
    if joins == 1 or grouped or ranked:
        return "medium"
    return "easy"


def _select_depth(select: exp.Select) -> int:
    depth, node = 0, select.parent
    while node is not None:
        depth += isinstance(node, exp.Select)
        node = node.parent
    return depth


def _normalize(rows: list[tuple]) -> list[tuple]:
    """Round floats so summation order cannot make identical results look different."""
    return [tuple(round(value, 6) if isinstance(value, float) else value for value in row) for row in rows]


def check_record(record: GoldenRecord, connection: sqlite3.Connection) -> list[str]:
    """Return the problems that make a record unusable as ground truth."""
    try:
        sql = validate_sql(record.golden_sql)
    except SQLValidationError as error:
        return [f"validator rejected golden_sql: {error}"]
    try:
        rows = _normalize(connection.execute(sql).fetchall())
    except sqlite3.Error as error:
        return [f"golden_sql failed to execute: {error}"]
    problems = []
    if record.answerable and not rows:
        problems.append("answerable question returns no rows")
    if record.order_matters and sqlglot.parse_one(sql, read="sqlite").args.get("order") is None:
        problems.append("order_matters is true but the outer query has no ORDER BY")
    connection.execute("PRAGMA reverse_unordered_selects = ON")
    try:
        reversed_rows = _normalize(connection.execute(sql).fetchall())
    finally:
        connection.execute("PRAGMA reverse_unordered_selects = OFF")
    stable = rows == reversed_rows if record.order_matters else Counter(rows) == Counter(reversed_rows)
    if not stable:
        problems.append("result depends on scan order: add a deterministic tiebreak")
    return problems


def validate_golden(records: list[GoldenRecord]) -> ValidationReport:
    report = ValidationReport()
    connection = get_connection()
    try:
        for record in records:
            report.difficulty_counts[record.difficulty] += 1
            report.category_counts.update(record.categories)
            report.unanswerable += not record.answerable
            report.paraphrases += record.paraphrase_of is not None
            if problems := check_record(record, connection):
                report.errors[record.id] = problems
            elif record.answerable and (suggested := suggest_difficulty(record.golden_sql)) != record.difficulty:
                report.warnings[record.id] = [f"labelled {record.difficulty}, SQL shape suggests {suggested}"]
    finally:
        connection.close()
    return report


def _print_report(report: ValidationReport, total: int) -> None:
    print(f"{total} records ({report.paraphrases} paraphrases, {report.unanswerable} unanswerable)")
    print("Difficulty: " + ", ".join(f"{level}={report.difficulty_counts[level]}" for level in DIFFICULTIES))
    print("Categories: " + ", ".join(f"{name}={count}" for name, count in report.category_counts.most_common()))
    for title, issues in (("Warnings", report.warnings), ("Errors", report.errors)):
        if issues:
            print(f"\n{title}:")
            for record_id, messages in issues.items():
                for message in messages:
                    print(f"  {record_id}: {message}")


def main() -> int:
    try:
        records = load_golden()
    except DatasetError as error:
        print(f"Dataset error: {error}", file=sys.stderr)
        return 1
    report = validate_golden(records)
    _print_report(report, len(records))
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
