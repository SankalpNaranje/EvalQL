"""Golden results are computed by executing golden_sql at run time, cached per database hash."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable

from evalql.config import EVAL_CACHE_DIR
from evalql.core.access_policy import load_policy
from evalql.core.context import PipelineContext
from evalql.evals.datasets.loader import file_sha256
from evalql.evals.datasets.schemas import GoldenRecord
from evalql.evals.scorers.execution import ResultSet
from evalql.infrastructure.database import execute_query


def _encode(value):
    return {"$bytes": bytes(value).hex()} if isinstance(value, (bytes, bytearray, memoryview)) else value


def _decode(value):
    return bytes.fromhex(value["$bytes"]) if isinstance(value, dict) and "$bytes" in value else value


def _sql_hash(sql: str) -> str:
    return hashlib.sha256(sql.encode()).hexdigest()[:16]


def golden_results(records: Iterable[GoldenRecord], context: PipelineContext) -> dict[str, ResultSet]:
    """Execute each golden query with the same read-only executor the pipeline uses.

    Results are cached in data/evals/cache/golden_<db hash>.json and reused while both the
    database file and the record's golden_sql are unchanged.
    """
    db_hash = file_sha256(context.db_path)
    cache_path = EVAL_CACHE_DIR / f"golden_{db_hash[:16]}.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    policy = load_policy("default")
    results, changed = {}, False
    for record in records:
        entry = cache.get(record.id)
        if entry is None or entry["sql_hash"] != _sql_hash(record.golden_sql):
            query = execute_query(record.golden_sql, db_path=context.db_path, policy=policy)
            entry = {"sql_hash": _sql_hash(record.golden_sql), "columns": query.columns,
                     "rows": [[_encode(value) for value in row] for row in query.rows]}
            cache[record.id], changed = entry, True
        results[record.id] = ResultSet(entry["columns"], [[_decode(value) for value in row] for row in entry["rows"]])
    if changed:
        EVAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return results
