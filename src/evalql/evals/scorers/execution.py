"""Execution Accuracy (EX) and result-set accuracy: compare what two queries return.

Value rules: None equals only None; numbers compare with math.isclose(rel_tol=1e-6,
abs_tol=1e-9) (ints exactly); strings compare after stripping outer whitespace; bytes by value.
Column names and order are ignored: each golden column is matched to a predicted column with
the same value vector (as a multiset, or in order when order_matters).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

REL_TOL, ABS_TOL = 1e-6, 1e-9
_SORT_DIGITS = 6           # significant digits used only to sort and bucket numbers
_MAX_ASSIGNMENTS = 5_000   # column assignments tried before giving up on duplicate-heavy results
_MISSING = object()        # stands in for a golden column with no predicted counterpart


@dataclass(frozen=True)
class ResultSet:
    columns: list[str]
    rows: list[list]

    @property
    def width(self) -> int:
        return len(self.columns) if self.columns else (len(self.rows[0]) if self.rows else 0)

    def column(self, index: int) -> list:
        return [row[index] for row in self.rows]


def values_equal(left, right) -> bool:
    if left is None or right is None:
        return left is None and right is None
    left_number, right_number = _is_number(left), _is_number(right)
    if left_number and right_number:
        if isinstance(left, int) and isinstance(right, int):
            return left == right
        return math.isclose(float(left), float(right), rel_tol=REL_TOL, abs_tol=ABS_TOL)
    if left_number or right_number:
        return False
    if isinstance(left, str) and isinstance(right, str):
        return left.strip() == right.strip()
    return left == right


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def value_key(value) -> tuple:
    """Hashable, sortable key; numbers are rounded so near-equal values share a key."""
    if value is None:
        return (0, 0)
    if _is_number(value):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return (5, str(number))   # own bucket: never compared with a float key
        return (1, float(f"{number:.{_SORT_DIGITS}g}") if abs(number) > ABS_TOL else 0.0)
    if isinstance(value, str):
        return (2, value.strip())
    if isinstance(value, (bytes, bytearray, memoryview)):
        return (3, bytes(value).hex())
    return (4, repr(value))


def _sequences_equal(left: Sequence, right: Sequence, ordered: bool, key) -> bool:
    """Element-wise equality, after sorting both sides when order does not matter."""
    if len(left) != len(right):
        return False
    if not ordered:
        left, right = sorted(left, key=key), sorted(right, key=key)
    return all(_items_equal(a, b) for a, b in zip(left, right))


def _items_equal(left, right) -> bool:
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(values_equal(a, b) for a, b in zip(left, right))
    return values_equal(left, right)


def _row_key(row: Sequence) -> tuple:
    return tuple(value_key(value) for value in row)


def find_column_assignment(golden: ResultSet, predicted: ResultSet, ordered: bool) -> list[int] | None:
    """Predicted column index for each golden column such that the projected rows match, or None."""
    if len(golden.rows) != len(predicted.rows) or predicted.width < golden.width:
        return None
    candidates = [[p for p in range(predicted.width)
                   if _sequences_equal(golden.column(g), predicted.column(p), ordered, value_key)]
                  for g in range(golden.width)]
    if any(not options for options in candidates):
        return None
    for tried, assignment in enumerate(itertools.product(*candidates)):
        if tried >= _MAX_ASSIGNMENTS:
            break
        if len(set(assignment)) != len(assignment):
            continue
        projected = [[row[p] for p in assignment] for row in predicted.rows]
        if _sequences_equal(golden.rows, projected, ordered, _row_key):
            return list(assignment)
    return None


def execution_accuracy(golden: ResultSet, predicted: ResultSet | None, *, order_matters: bool,
                       answerable: bool, predicted_refused: bool) -> dict:
    """EX verdict: ``ex_strict`` (same columns and rows, nothing extra) and ``ex_lenient``
    (all golden columns present with identical values; extra predicted columns allowed).
    Unanswerable questions pass only when the model returned CANNOT_ANSWER.
    """
    if not answerable:
        return {"ex_strict": predicted_refused, "ex_lenient": predicted_refused, "column_assignment": None}
    if predicted is None or predicted_refused:
        return {"ex_strict": False, "ex_lenient": False, "column_assignment": None}
    assignment = find_column_assignment(golden, predicted, order_matters)
    lenient = assignment is not None
    return {"ex_strict": lenient and predicted.width == golden.width, "ex_lenient": lenient,
            "column_assignment": assignment}


def _overlap(left: Sequence, right: Sequence) -> int:
    return sum((Counter(left) & Counter(right)).values())


def _pair_columns(golden: ResultSet, predicted: ResultSet) -> list[int | None]:
    """Greedy best match of each golden column to a distinct predicted column by value overlap."""
    golden_keys = [[value_key(v) for v in golden.column(g)] for g in range(golden.width)]
    predicted_keys = [[value_key(v) for v in predicted.column(p)] for p in range(predicted.width)]
    scores = sorted(((_overlap(golden_keys[g], predicted_keys[p]), -abs(g - p), g, p)
                     for g in range(golden.width) for p in range(predicted.width)), reverse=True)
    pairing: list[int | None] = [None] * golden.width
    used: set[int] = set()
    for score, _, g, p in scores:
        if score > 0 and pairing[g] is None and p not in used:
            pairing[g] = p
            used.add(p)
    return pairing


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def result_set_accuracy(golden: ResultSet, predicted: ResultSet | None, column_assignment: list[int] | None = None) -> dict:
    """Row precision/recall/F1 (multiset overlap after column matching), row_count_match and
    value_match_rate (share of golden cells found in the matched predicted column)."""
    if predicted is None:
        return {"row_precision": 0.0, "row_recall": 0.0, "row_f1": 0.0, "row_count_match": False, "value_match_rate": 0.0}
    pairing = column_assignment if column_assignment is not None else _pair_columns(golden, predicted)
    projected = [tuple(value_key(row[p]) if p is not None else _MISSING for p in pairing) for row in predicted.rows]
    golden_rows = [_row_key(row) for row in golden.rows]
    overlap = _overlap(golden_rows, projected)
    if not golden.rows and not predicted.rows:
        precision = recall = 1.0
    else:
        precision = overlap / len(predicted.rows) if predicted.rows else 0.0
        recall = overlap / len(golden.rows) if golden.rows else 0.0
    total_cells = golden.width * len(golden.rows)
    matched_cells = sum(_overlap([value_key(v) for v in golden.column(g)], [value_key(v) for v in predicted.column(p)])
                        for g, p in enumerate(pairing) if p is not None)
    return {"row_precision": precision, "row_recall": recall, "row_f1": _f1(precision, recall),
            "row_count_match": len(golden.rows) == len(predicted.rows),
            "value_match_rate": matched_cells / total_cells if total_cells else float(not predicted.rows)}


def result_diff(golden: ResultSet, predicted: ResultSet | None, sample: int = 5) -> dict:
    """Rows missing from / extra in the prediction (by full-row value), with small samples."""
    if predicted is None:
        return {"missing": len(golden.rows), "extra": 0, "missing_sample": golden.rows[:sample], "extra_sample": []}
    golden_counter = Counter(_row_key(row) for row in golden.rows)
    predicted_counter = Counter(_row_key(row) for row in predicted.rows)
    missing, extra = golden_counter - predicted_counter, predicted_counter - golden_counter
    missing_rows = [row for row in golden.rows if _row_key(row) in missing][:sample]
    extra_rows = [row for row in predicted.rows if _row_key(row) in extra][:sample]
    return {"missing": sum(missing.values()), "extra": sum(extra.values()),
            "missing_sample": missing_rows, "extra_sample": extra_rows}


def result_fingerprint(result: ResultSet | None, ordered: bool) -> str | None:
    """Stable hash of a result's values (column names ignored) for consistency across repeats."""
    if result is None:
        return None
    rows = [_row_key(row) for row in result.rows]
    if not ordered:
        rows = sorted(rows)
    return hashlib.sha256(json.dumps(rows, default=str).encode()).hexdigest()[:16]
