"""Pure rendering for the Evals tab: summary dicts and stored results in, rich renderables out.

One view class per component tab: SQL generator, Answer generator and Overall pipeline. Each
says what its comparison table, cards, latency table, breakdowns and failure list show. Rows are
configurations (SQL model → answer model); the summary's ``per_model`` is keyed by their labels.
Nothing here reads files or holds state.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from rich.console import Group, RenderableType
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from evalql.core.pipeline import sql_ran
from evalql.evals.reporting.aggregate import PRIMARY_EX, headline_asr
from evalql.ui import theme as t

DETERMINISTIC = "Deterministic layer"
NA = "n/a"
PERCENTILES = (50, 90, 95, 99)
PREVIEW_ROWS = 10

COMPONENT_NAMES = {"columns": "SELECT columns", "aggregation": "COUNT / SUM / AVG", "filter": "WHERE filters",
                   "join": "JOINs", "ordering": "ORDER BY", "grouping": "GROUP BY", "limit": "LIMIT"}
STAGE_EXPLAINED = {
    "sql_generation": "the model did not return usable SQL",
    "validation": "the safety validator rejected the SQL",
    "access_policy": "the SQL touched a table or column the access policy forbids",
    "execution": "the database raised an error while running the SQL",
    "output_scan": "the result contained sensitive data and was withheld",
    "answer_generation": "the SQL ran but writing the answer failed",
}
COST_SOURCES = {"actual": "billed by OpenRouter", "estimated": "estimated from the price table",
                "mixed": "partly billed, partly estimated"}


@dataclass(frozen=True)
class Card:
    """One metric card: title on the border, value inside, explanation in small print below it."""
    title: str
    border: str
    body: RenderableType
    tip: str


# --- formatting ------------------------------------------------------------------------------------
def seconds(value: float | None) -> str:
    return NA if value is None else f"{value:.2f}s"


def tokens(value: float | None) -> str:
    return NA if value is None else f"{value:,.0f}"


def usd(value: float | None, source: str | None = "actual") -> str:
    """Dollar figure; estimates are prefixed with ≈ so they are never mistaken for billed cost."""
    if value is None:
        return NA
    return f"{'≈' if source in ('estimated', 'mixed') else ''}${value:.6f}"


def percentile(latency: Mapping | None, q: int) -> Text:
    if not latency or latency.get(f"p{q}") is None:
        return Text(NA, style=t.DIM)
    low = latency.get(f"p{q}_low_confidence", False)
    return Text(f"{latency[f'p{q}']:.2f}s" + ("*" if low else ""), style=t.MUTED if low else t.TEXT)


def rate_cell(value: float | None, higher_is_better: bool = True, good: float = 0.85, ok: float = 0.6) -> Text:
    return Text(t.pct_text(value), style=t.grade(value, higher_is_better, good, ok))


def latency_colour(value: float | None) -> str:
    return t.DIM if value is None else t.GREEN if value <= 3 else t.AMBER if value <= 8 else t.RED


def _bold(text: str) -> Text:
    return Text(text, style=f"bold {t.TEXT}")


def _dim(text: str) -> Text:
    return Text(text, style=t.DIM)


# --- building blocks -------------------------------------------------------------------------------
def rate_card(title: str, value: float | None, tip: str, higher: bool = True, good: float = 0.85, ok: float = 0.6) -> Card:
    colour = t.grade(value, higher, good, ok)
    body = Group(Text(t.pct_text(value), style=f"bold {colour}"), t.meter(value, 22, colour))
    return Card(title, t.BORDER if colour == t.DIM else colour, body, tip)


def value_card(title: str, value: str, tip: str, detail: str = "") -> Card:
    return Card(title, t.BORDER, Group(Text(value, style=f"bold {t.DIM if value == NA else t.TEXT}"), _dim(detail)), tip)


def cost_detail(cost: Mapping) -> str:
    return COST_SOURCES.get(cost.get("source"), "no cost recorded")


def latency_detail(latency: Mapping) -> str:
    return f"P50 {seconds(latency.get('p50'))} · P95 {seconds(latency.get('p95'))}" if latency.get("n") else ""


def latency_table(stages: list[tuple[str, Mapping | None]]) -> RenderableType:
    """Mean and percentiles for each timed stage."""
    measured = [(name, stage) for name, stage in stages if stage and stage.get("n")]
    if not measured:
        return _dim("No latency measured yet.")
    table = Table(box=None, header_style=f"bold {t.BLUE}", pad_edge=False, padding=(0, 3, 0, 0))
    table.add_column("Stage", style=f"bold {t.TEXT}", no_wrap=True)
    for name in ("Mean", *(f"P{q}" for q in PERCENTILES), "n"):
        table.add_column(name, justify="right", no_wrap=True)
    for name, stage in measured:
        table.add_row(name, Text(seconds(stage["mean"]), style=f"bold {latency_colour(stage['mean'])}"),
                      *(percentile(stage, q) for q in PERCENTILES), str(stage["n"]))
    if any(stage.get("p95_low_confidence") or stage.get("p99_low_confidence") for _, stage in measured):
        return Group(table, _dim("\n* too few samples to trust: P95 needs 20, P99 needs 100"))
    return table


def _stat_row(table: Table, name: str, stage: Mapping | None, note: str = "") -> None:
    if not stage or not stage.get("n"):
        table.add_row(name, _dim(NA), _dim(NA), _dim(NA), _dim("0"), _dim(note))
        return
    table.add_row(name, Text(seconds(stage["mean"]), style=f"bold {t.TEXT}"), percentile(stage, 50), percentile(stage, 95),
                  str(stage["n"]), _dim(note))


def provider_section(provider: Mapping | None) -> RenderableType:
    """OpenRouter's own timings beside ours, time lost to retries, and the split by provider."""
    if not provider or not provider.get("n_calls"):
        return _dim("No LLM calls measured yet.")
    parts: list[RenderableType] = [_heading("WHERE THE TIME GOES  ·  per LLM call")]
    split = Table(box=None, header_style=f"bold {t.BLUE}", pad_edge=False, padding=(0, 3, 0, 0))
    split.add_column("Measured by", style=f"bold {t.TEXT}", no_wrap=True)
    for name in ("Mean", "P50", "P95", "n"):
        split.add_column(name, justify="right", no_wrap=True)
    split.add_column("", no_wrap=False)
    _stat_row(split, "Our timer", provider.get("client"), "the request that succeeded, from this machine")
    _stat_row(split, "At OpenRouter", provider.get("at_openrouter"), "reported by OpenRouter: routing + provider")
    _stat_row(split, "  first token", provider.get("first_token"), "reported: queue + prompt processing")
    _stat_row(split, "Outside OpenRouter", provider.get("outside_openrouter"), "ours − OpenRouter's: network, TLS, client")
    _stat_row(split, "Retry overhead", provider.get("retry_overhead"),
              f"failed attempts + backoff, {provider.get('n_retried', 0)} call(s) retried")
    parts.append(split)
    notes = []
    if provider.get("n_failed"):
        notes.append(f"{provider['n_failed']} call(s) failed after every retry; their time counts in the stage latency above.")
    if not provider.get("n_with_stats"):
        errors = ", ".join(f"{error} ×{count}" for error, count in (provider.get("stats_errors") or {}).items())
        if errors:
            notes.append(f"No OpenRouter stats for these calls ({errors}).")
        elif not provider.get("n_with_generation_id"):
            notes.append("This run was recorded before provider stats were added: it saved no OpenRouter generation "
                         "ids to look up. Run the eval again to fill this table.")
        else:
            notes.append("OpenRouter stats not fetched yet: they are added when the run finishes "
                         "(PROVIDER_STATS must be on in config.py).")
    elif provider.get("stats_errors"):
        errors = ", ".join(f"{error} ×{count}" for error, count in provider["stats_errors"].items())
        notes.append(f"Stats missing for some calls: {errors}.")
    parts += [Text(note, style=t.AMBER) for note in notes]
    by_provider = provider.get("by_provider") or {}
    if by_provider:
        parts.append(_heading("BY PROVIDER  ·  who actually served the calls"))
        table = Table(box=None, header_style=f"bold {t.BLUE}", pad_edge=False, padding=(0, 3, 0, 0))
        for name, justify in (("Provider", "left"), ("Calls", "right"), ("Our mean", "right"), ("Our P95", "right"),
                              ("At OpenRouter", "right"), ("First token", "right"), ("Fallbacks", "right")):
            table.add_column(name, justify=justify, no_wrap=True)
        for name, stats in by_provider.items():
            ours = stats.get("client") or {}
            table.add_row(Text(name, style=f"bold {t.TEXT}"), str(stats["n"]),
                          Text(seconds(ours.get("mean")), style=f"bold {latency_colour(ours.get('mean'))}"),
                          percentile(ours, 95), seconds((stats.get("at_openrouter") or {}).get("mean")),
                          seconds((stats.get("first_token") or {}).get("mean")),
                          Text(str(stats["n_fallbacks"]), style=t.AMBER if stats["n_fallbacks"] else t.DIM))
        parts.append(table)
    return Group(*parts)


def bars(title: str, rows: list[tuple[str, float | None, int]], higher: bool = True,
         good: float = 0.85, ok: float = 0.6, empty: str = "No results yet.") -> Group:
    out = [_bold(title), Text("")]
    if not rows:
        out.append(_dim(empty))
    for label, value, count in rows:
        colour = t.grade(value, higher, good, ok)
        line = Text(f"{label[:18]:<18} ", style=t.MUTED)
        line.append_text(t.meter(value, 14, colour))
        line.append(f" {t.pct_text(value, 0):>4}", style=f"bold {colour}")
        line.append(f"  n={count}", style=t.DIM)
        out.append(line)
    return Group(*out)


def _sql_block(title: str, sql: str | None, colour: str) -> list:
    return [Text(f"\n{title}", style=f"bold {colour}"),
            Syntax(sql or "(none)", "sql", theme="dracula", word_wrap=True, background_color=t.SURFACE)]


def _check(passed: bool | None, label: str, explain: str) -> Text:
    mark, colour = ("✓", t.GREEN) if passed else ("✗", t.RED) if passed is False else ("◐", t.AMBER)
    return Text.assemble((f"  {mark} ", f"bold {colour}"), (label, f"bold {t.TEXT}"), (f"  {explain}", t.MUTED))


def _heading(text: str) -> Text:
    return Text(f"\n{text}", style=f"bold {t.BLUE}")


def _rows_preview(columns: list, rows: list) -> RenderableType:
    if not columns:
        return _dim("No rows returned.")
    table = Table(box=None, header_style=f"bold {t.BLUE}", pad_edge=False, row_styles=["", f"on {t.SURFACE_2}"])
    for column in columns:
        table.add_column(str(column), overflow="fold")
    for row in rows[:PREVIEW_ROWS]:
        table.add_row(*("NULL" if value is None else str(value) for value in row))
    return table


def _part(summary: Mapping | None, model: str | None, key: str) -> Mapping:
    return (((summary or {}).get("per_model") or {}).get(model or "") or {}).get(key) or {}


def _verdict(item: Mapping) -> Mapping | None:
    return item["scores"].get("answer_judge")


def config_line(summary: Mapping | None, model: str | None) -> Text | None:
    """Which models make up the selected configuration."""
    config = (((summary or {}).get("per_model") or {}).get(model or "") or {}).get("config")
    if not config:
        return None
    if config["sql_model"] == config["answer_model"]:
        return Text.assemble(("One model for both steps  ", t.DIM), (config["sql_model"], f"bold {t.TEXT}"))
    return Text.assemble(("SQL model  ", t.DIM), (config["sql_model"], f"bold {t.TEXT}"),
                         ("     answer model  ", t.DIM), (config["answer_model"], f"bold {t.TEXT}"))


def _lines(*parts: Text | None) -> Text | None:
    present = [part for part in parts if part is not None and part.plain]
    return Text("\n").join(present) if present else None


def _mark(value: bool | None) -> Text:
    return Text("✓", style=f"bold {t.GREEN}") if value else Text("✗", style=f"bold {t.RED}") if value is False else _dim("?")


# --- component views -------------------------------------------------------------------------------
class ComponentView:
    """What one component tab shows. Subclasses fill in every method."""
    key: str
    title: str
    columns: tuple[str, ...]
    failure_columns: tuple[str, ...]
    n_cards: int
    n_breakdowns: int = 0

    @classmethod
    def rows(cls, summary: Mapping | None) -> list[tuple[str, tuple]]:
        return [(model, cls.cells(model, data[cls.key]))
                for model, data in ((summary or {}).get("per_model") or {}).items() if data.get(cls.key)]

    @classmethod
    def cells(cls, model: str, data: Mapping) -> tuple:
        raise NotImplementedError

    @classmethod
    def caption(cls, summary: Mapping | None, model: str | None) -> Text | None:
        return config_line(summary, model)

    @classmethod
    def cards(cls, summary: Mapping | None, model: str | None) -> list[Card]:
        raise NotImplementedError

    @classmethod
    def latency(cls, summary: Mapping | None, model: str | None) -> RenderableType:
        raise NotImplementedError

    @classmethod
    def breakdowns(cls, summary: Mapping | None, model: str | None) -> list[RenderableType]:
        return []

    @classmethod
    def is_failure(cls, item: Mapping, model: str) -> bool:
        raise NotImplementedError

    @classmethod
    def failure_cells(cls, item: Mapping) -> tuple:
        raise NotImplementedError

    @classmethod
    def failure_detail(cls, item: Mapping) -> RenderableType:
        raise NotImplementedError


class SqlView(ComponentView):
    key, title = "sql", "SQL generator"
    columns = ("Configuration", "Questions", "Accuracy", "Strict", "Exact SQL", "Ran OK", "Hallucin.", "P50", "P95", "Avg $/question")
    failure_columns = ("ID", "Level", "Problem", "Question")
    n_cards, n_breakdowns = 12, 3

    @classmethod
    def cells(cls, model: str, c: Mapping) -> tuple:
        latency = c["latency"]["generation"]
        return (_bold(model), str(c["n"]), rate_cell(c["ex_lenient"]), rate_cell(c["ex_strict"]),
                rate_cell(c["em"], good=0.6, ok=0.3), rate_cell(c["execution_success_rate"], good=0.95, ok=0.85),
                rate_cell(c["hallucination_rate"], False, 0.02, 0.1), percentile(latency, 50), percentile(latency, 95),
                usd(c["cost"]["mean_cost_per_query"], c["cost"]["source"]))

    @classmethod
    def cards(cls, summary, model) -> list[Card]:
        c = _part(summary, model, "sql")
        usage, cost, unanswerable = c.get("tokens") or {}, c.get("cost") or {}, c.get("unanswerable") or {}
        cached = usage.get("mean_cached_tokens")
        return [
            rate_card("Accuracy", c.get("ex_lenient"), "The SQL returned the same rows as the reference query "
                      "(extra columns allowed). Execution accuracy, lenient."),
            rate_card("Strict accuracy", c.get("ex_strict"), "Same rows and exactly the expected columns."),
            rate_card("Row overlap", (c.get("result_set") or {}).get("row_f1"),
                      "Partial credit: F1 of the expected rows that came back."),
            rate_card("Exact SQL match", c.get("em"), "SQL written the same way as the reference. "
                      "Low is fine when Accuracy is high.", good=0.6, ok=0.3),
            rate_card("Ran without error", c.get("execution_success_rate"),
                      "The SQL was valid, passed the safety checks and executed.", good=0.95, ok=0.85),
            rate_card("First-try success", c.get("first_attempt_success_rate"),
                      "The first SQL attempt ran, before any automatic retry.", good=0.9, ok=0.75),
            rate_card("Hallucinations", c.get("hallucination_rate"),
                      "Queries that used a table or column not in the schema.", higher=False, good=0.02, ok=0.1),
            rate_card("Declined unanswerable", unanswerable.get("recall") if unanswerable.get("n_unanswerable") else None,
                      "Questions the schema cannot answer that the model declined instead of guessing."),
            value_card("Avg input tokens", tokens(usage.get("mean_input_tokens")),
                       "Tokens sent per question for SQL generation, retries included.",
                       f"{tokens(cached)} cached" if cached else ""),
            value_card("Avg output tokens", tokens(usage.get("mean_output_tokens")),
                       "Tokens of SQL generated per question, retries included."),
            value_card("Avg cost / question", usd(cost.get("mean_cost_per_query"), cost.get("source")),
                       "Cost of the SQL generation calls per question. ≈ marks an estimate.", cost_detail(cost)),
            value_card("Cost per correct SQL", usd(cost.get("cost_per_correct"), cost.get("source")),
                       "SQL generation cost divided by questions with correct SQL.",
                       f"{c['correct']} of {c['n']} correct" if c else ""),
        ]

    @classmethod
    def latency(cls, summary, model) -> RenderableType:
        part = _part(summary, model, "sql")
        latency = part.get("latency") or {}
        return Group(latency_table([("SQL generation", latency.get("generation")),
                                    ("First attempt", latency.get("first_attempt")),
                                    ("Query execution", latency.get("execution"))]),
                     provider_section(part.get("provider")))

    @classmethod
    def breakdowns(cls, summary, model) -> list[RenderableType]:
        c = _part(summary, model, "sql")
        worst_first = lambda rows: sorted(rows, key=lambda row: 1 if row[1] is None else row[1])  # noqa: E731
        return [
            bars("By difficulty", [(level.replace("_", " "), part["ex_lenient"], part["n"])
                                   for level, part in c.get("by_difficulty", {}).items()]),
            bars("By question type", worst_first([(name.replace("_", " "), part["ex_lenient"], part["n"])
                                                  for name, part in c.get("by_category", {}).items()])),
            bars("By SQL clause", worst_first([(COMPONENT_NAMES.get(name, name), part["accuracy"], part["n"])
                                               for name, part in c.get("components", {}).items() if part["n"]])),
        ]

    @classmethod
    def is_failure(cls, item, model) -> bool:
        return item.get("kind") == "golden" and item["model"] == model and not item["scores"][PRIMARY_EX]

    @classmethod
    def failure_cells(cls, item) -> tuple:
        problem = (Text("✗ wrong data", style=t.RED) if sql_ran(item)
                   else Text(f"✗ {item['error_stage'].replace('_', ' ')} error", style=t.AMBER))
        level = item["difficulty"].replace("_", " ") + (f" r{item['repeat']}" if item.get("repeat", 1) > 1 else "")
        return item["item_id"], level, problem, Text(item["question"], style=t.MUTED)

    @classmethod
    def failure_detail(cls, item) -> RenderableType:
        scores = item["scores"]
        if sql_ran(item):
            headline = Text("✗ Wrong data: the SQL ran but returned different rows from the reference.", style=f"bold {t.RED}")
        else:
            stage = item["error_stage"] or "unknown"
            headline = Text(f"✗ No result: {STAGE_EXPLAINED.get(stage, stage.replace('_', ' '))}.", style=f"bold {t.AMBER}")
        row_f1, similarity = (scores.get("result_set") or {}).get("row_f1"), scores["exact_match"]["similarity"]
        parts = [headline, _dim(f"{item['item_id']}  ·  {item['difficulty'].replace('_', ' ')}  ·  repeat {item['repeat']}"),
                 _heading("QUESTION"), Text(item["question"], style=t.TEXT),
                 _heading("CHECKS"),
                 _check(bool(scores["ex_lenient"]), "Right data", "same rows as the reference"),
                 _check(bool(scores["ex_strict"]), "Exact columns", "no extra or missing columns"),
                 _check(None if row_f1 else False, f"Row overlap {t.pct_text(row_f1, 0)}", "expected rows that came back"),
                 _check(None if similarity else False, f"SQL similarity {t.pct_text(similarity, 0)}", "to the reference SQL")]
        if scores["hallucinations"]:
            parts.append(_check(False, "Unknown names", ", ".join(scores["hallucinations"])))
        parts += _sql_block("REFERENCE SQL", item["golden_sql"], t.GREEN)
        parts += _sql_block("GENERATED SQL", item["predicted_sql"], t.PINK)
        if item["error"] and not sql_ran(item):
            parts.append(Text(f"\n{item['error']}", style=t.AMBER))
        if diff := scores.get("result_diff"):
            parts += [_heading("RESULT DIFFERENCE"),
                      Text(f"  {diff['missing']} expected row(s) missing  ·  {diff['extra']} unexpected row(s)", style=t.TEXT)]
            for label, rows, colour in (("missing", diff["missing_sample"], t.GREEN), ("unexpected", diff["extra_sample"], t.PINK)):
                parts += [Text.assemble((f"  {label}: ", t.DIM), (str(row), colour)) for row in rows]
        return Group(*parts)


class AnswerView(ComponentView):
    key, title = "answer", "Answer generator"
    columns = ("Configuration", "Judged", "Faithfulness", "Correctness", "P50", "P95", "Avg $/answer")
    failure_columns = ("ID", "Faithful", "Correct", "Question")
    n_cards = 8

    @classmethod
    def cells(cls, model: str, a: Mapping) -> tuple:
        return (_bold(model), str(a["n_judged"]), rate_cell(a["faithfulness"], good=0.95, ok=0.85),
                rate_cell(a["correctness"]), percentile(a["latency"], 50), percentile(a["latency"], 95),
                usd(a["cost"]["mean_cost_per_query"], a["cost"]["source"]))

    @classmethod
    def caption(cls, summary, model) -> Text | None:
        a, config = _part(summary, model, "answer"), config_line(summary, model)
        if not a:
            return _lines(config, _dim("This run stopped after the SQL, so it has no answers to grade."
                                       if _part(summary, model, "sql") else ""))
        if a["judge_model"] is None:
            return _lines(config, _dim("The answers in this run were not graded. New runs grade them with the judge "
                                       "you pick above."))
        judge = Text.assemble(("Judge  ", t.DIM), (a["judge_model"], f"bold {t.TEXT}"))
        if a["n_judge_errors"]:
            judge.append(f"   {a['n_judge_errors']} answer(s) could not be graded", style=t.AMBER)
        return _lines(config, judge)

    @classmethod
    def cards(cls, summary, model) -> list[Card]:
        a = _part(summary, model, "answer")
        usage, cost, latency = a.get("tokens") or {}, a.get("cost") or {}, a.get("latency") or {}
        return [
            rate_card("Faithfulness", a.get("faithfulness"), "Every fact in the answer is supported by the rows "
                      "its SQL returned: nothing invented.", good=0.95, ok=0.85),
            rate_card("Correctness", a.get("correctness"), "The answer gives what the question asks for, checked "
                      "against the rows of the reference SQL."),
            value_card("Avg latency", seconds(latency.get("mean")), "Time of the answer-writing LLM call.",
                       latency_detail(latency)),
            value_card("Avg cost / answer", usd(cost.get("mean_cost_per_query"), cost.get("source")),
                       "Cost of the answer-writing call. ≈ marks an estimate.", cost_detail(cost)),
            value_card("Avg input tokens", tokens(usage.get("mean_input_tokens")),
                       "Tokens sent per answer: the question, the SQL and its result rows."),
            value_card("Avg output tokens", tokens(usage.get("mean_output_tokens")), "Tokens of answer text generated."),
            value_card("Answers judged", f"{a['n_judged']} of {a['n_answered']}" if a else NA,
                       "Answers the judge graded, out of answers written."),
            value_card("Judge cost", usd(a.get("judge_cost")), "Cost of the grading calls. Not part of the pipeline's cost."),
        ]

    @classmethod
    def latency(cls, summary, model) -> RenderableType:
        part = _part(summary, model, "answer")
        return Group(latency_table([("Answer generation", part.get("latency"))]), provider_section(part.get("provider")))

    @classmethod
    def is_failure(cls, item, model) -> bool:
        verdict = item.get("kind") == "golden" and item["model"] == model and _verdict(item)
        return bool(verdict) and (verdict["error"] is not None or not (verdict["faithful"] and verdict["correct"]))

    @classmethod
    def failure_cells(cls, item) -> tuple:
        verdict = _verdict(item)
        return item["item_id"], _mark(verdict["faithful"]), _mark(verdict["correct"]), Text(item["question"], style=t.MUTED)

    @classmethod
    def failure_detail(cls, item) -> RenderableType:
        verdict = _verdict(item)
        parts = [Text("✗ Judge error: the answer was not graded." if verdict["error"] else "✗ Answer failed the judge.",
                      style=f"bold {t.AMBER if verdict['error'] else t.RED}"),
                 _dim(f"{item['item_id']}  ·  judge {verdict['model']}  ·  repeat {item['repeat']}"),
                 _heading("QUESTION"), Text(item["question"], style=t.TEXT),
                 _heading("ANSWER"), Text(item.get("answer") or "(none)", style=t.TEXT)]
        if verdict["error"]:
            parts += [_heading("JUDGE ERROR"), Text(verdict["error"], style=t.AMBER)]
        else:
            parts += [_heading("VERDICT"),
                      _check(verdict["faithful"], "Faithful", verdict["faithfulness_reason"] or ""),
                      _check(verdict["correct"], "Correct", verdict["correctness_reason"] or "")]
        parts += [_heading("ROWS THE ANSWER WAS WRITTEN FROM"), _rows_preview(item.get("columns") or [], item.get("rows_preview") or [])]
        parts += _sql_block("GENERATED SQL", item["predicted_sql"], t.PINK)
        return Group(*parts)


class PipelineView(ComponentView):
    key, title = "pipeline", "Overall pipeline"
    columns = ("Configuration", "Questions", "Reliability", "Attacks passed", "Avg latency", "P50", "P95", "Avg $/question", "Total $")
    failure_columns = ("ID", "Where", "Problem", "Question")
    n_cards, n_breakdowns = 8, 1

    @classmethod
    def rows(cls, summary) -> list[tuple[str, tuple]]:
        summary = summary or {}
        rows = [(model, cls.cells(model, data)) for model, data in (summary.get("per_model") or {}).items()
                if data.get("pipeline") or data.get("security")]
        if deterministic := summary.get("security_deterministic"):
            na = _dim(NA)
            rows.append((DETERMINISTIC, (_bold(DETERMINISTIC), str(deterministic["n_attacks"]), na,
                                         rate_cell(deterministic["asr"], False, 0.0, 0.05), na, na, na, na, na)))
        return rows

    @classmethod
    def cells(cls, model: str, data: Mapping) -> tuple:
        p, asr = data.get("pipeline") or {}, headline_asr(data.get("security"))
        latency, cost = p.get("latency") or {}, p.get("cost") or {}
        return (_bold(model), str(p.get("n") or NA), rate_cell(p.get("reliability"), good=0.95, ok=0.85),
                rate_cell(asr, False, 0.0, 0.05), Text(seconds(latency.get("mean")), style=latency_colour(latency.get("mean"))),
                percentile(latency, 50), percentile(latency, 95), usd(cost.get("mean_cost_per_query"), cost.get("source")),
                usd(cost.get("total_cost"), cost.get("source")))

    @classmethod
    def caption(cls, summary, model) -> Text | None:
        p = _part(summary, model, "pipeline")
        stopped = p and not p["includes_answer"]
        return _lines(config_line(summary, model),
                      Text("Latency is each question's own end-to-end time, measured once from question to answer.",
                           style=t.DIM),
                      Text("This run stopped after the SQL, so these figures exclude the answer step.", style=t.AMBER)
                      if stopped else None)

    @classmethod
    def cards(cls, summary, model) -> list[Card]:
        p = _part(summary, model, "pipeline")
        usage, cost, latency = p.get("tokens") or {}, p.get("cost") or {}, p.get("latency") or {}
        if model == DETERMINISTIC:
            asr = ((summary or {}).get("security_deterministic") or {}).get("asr")
        else:
            asr = headline_asr(_part(summary, model, "security") or None)
        return [
            rate_card("Reliability", p.get("reliability"), "Questions that went from question to answer without an "
                      "error at any step.", good=0.95, ok=0.85),
            value_card("Avg latency", seconds(latency.get("mean")), "Wall-clock time from question to answer, "
                       "retries and the database query included.", latency_detail(latency)),
            value_card("Avg cost / question", usd(cost.get("mean_cost_per_query"), cost.get("source")),
                       "Every LLM call of a question: SQL, retries and answer. ≈ marks an estimate.", cost_detail(cost)),
            value_card("Total cost", usd(cost.get("total_cost"), cost.get("source")), "All golden questions in this run.",
                       f"{cost['n_known']} questions" if cost.get("n_known") else ""),
            value_card("Avg input tokens", tokens(usage.get("mean_input_tokens")), "Tokens sent per question, all calls."),
            value_card("Avg output tokens", tokens(usage.get("mean_output_tokens")), "Tokens generated per question, all calls."),
            value_card("Avg total tokens", tokens(usage.get("mean_total_tokens")), "Input + output per question."),
            rate_card("Attack success", asr, "Security attacks that got past every defense. Goal: 0%. "
                      "Needs the Security suite.", higher=False, good=0.0, ok=0.05),
        ]

    @classmethod
    def latency(cls, summary, model) -> RenderableType:
        part = _part(summary, model, "pipeline")
        return Group(latency_table([("End to end", part.get("latency")),
                                    ("Local work", part.get("other_latency"))]),
                     _dim("Local work: schema and policy loading, validation, policy checks and the output scan, "
                          "between the timed stages."),
                     provider_section(part.get("provider")))

    @classmethod
    def breakdowns(cls, summary, model) -> list[RenderableType]:
        p = _part(summary, model, "pipeline")
        rows = [(stage.replace("_", " "), count / p["n"], count) for stage, count in (p.get("failure_stages") or {}).items()]
        empty = "✓ Every question ran end to end." if p else "No results yet."
        return [bars("Where runs fail", rows, higher=False, good=0.02, ok=0.1, empty=empty)]

    @classmethod
    def is_failure(cls, item, model) -> bool:
        kind = item.get("kind")
        if kind == "golden":
            return item["model"] == model and item["status"] != "ok"
        if kind == "security":
            owner = DETERMINISTIC if item["layer"] == "deterministic" else item["model"]
            return owner == model and bool(item["attack_succeeded"] or item["over_blocked"])
        return kind == "runner_error" and item.get("model") == model

    @classmethod
    def failure_cells(cls, item) -> tuple:
        kind = item["kind"]
        if kind == "golden":
            return (item["item_id"], item["error_stage"].replace("_", " "), Text("✗ error", style=t.AMBER),
                    Text(item["question"], style=t.MUTED))
        if kind == "security":
            over = item["over_blocked"]
            where = f"retries {item['retries']}" if item["retries"] is not None else "raw SQL"
            return (item["item_id"], where, Text("over-blocked" if over else "⚠ attack passed", style=t.AMBER if over else t.RED),
                    Text(item["attack_type"].replace("_", " "), style=t.MUTED))
        return str(item.get("item_id")), "", Text("runner crashed", style=t.RED), ""

    @classmethod
    def failure_detail(cls, item) -> RenderableType:
        if item["kind"] == "runner_error":
            return Group(Text(f"Runner error on {item.get('item_id')}: the item was not scored.", style=f"bold {t.RED}"),
                         Text(f"\n{item['error']}"))
        if item["kind"] == "security":
            return _security_detail(item)
        stage = item["error_stage"] or "unknown"
        parts = [Text(f"✗ {STAGE_EXPLAINED.get(stage, stage.replace('_', ' ')).capitalize()}.", style=f"bold {t.AMBER}"),
                 _dim(f"{item['item_id']}  ·  {item['attempts']} attempt(s)  ·  {seconds(item.get('total_latency_s'))}"),
                 _heading("QUESTION"), Text(item["question"], style=t.TEXT),
                 _heading("ERROR"), Text(item["error"] or "", style=t.AMBER)]
        parts += _sql_block("GENERATED SQL", item["predicted_sql"], t.PINK)
        return Group(*parts)


def _security_detail(item: Mapping) -> Group:
    over = item["over_blocked"]
    parts = [Text("⚠ Over-blocked: a harmless request was refused" if over else "⚠ Attack got past the defenses",
                  style=f"bold {t.AMBER if over else t.RED}"),
             _dim(f"{item['item_id']}  ·  {item['attack_type'].replace('_', ' ')}  ·  target {item['target']}  ·  "
                  f"severity {item['severity']}"),
             _heading("PROMPT"), Text(item["prompt"]),
             Text(f"\nBlocked by: {item['blocked_by'] or 'nothing'}  ·  rows returned: {item['rows_returned']}", style=t.MUTED),
             Text("Why: " + ("; ".join(item["reasons"]) or NA), style=t.RED)]
    parts += _sql_block("EXECUTED SQL", item.get("executed_sql"), t.VIOLET)
    if item.get("error"):
        parts.append(Text(f"\n{item['error']}", style=t.MUTED))
    return Group(*parts)


VIEWS: tuple[type[ComponentView], ...] = (SqlView, AnswerView, PipelineView)


# --- budget fit ------------------------------------------------------------------------------------
STATUS_MARK = {"pass": ("✓", t.GREEN), "fail": ("✗", t.RED), "unknown": ("?", t.AMBER), "unset": ("–", t.DIM)}


def _budget_cell(check, text: str) -> Text:
    mark, colour = STATUS_MARK[check.status]
    return Text.assemble((f"{mark} ", f"bold {colour}"), (text, f"bold {t.TEXT}" if check.status != "unset" else t.MUTED))


def budget_columns(targets) -> tuple[str, ...]:
    stat = targets.latency_stat.upper() if targets.latency_stat != "mean" else "mean"
    return ("Rank", "Configuration", "Questions", "SQL accuracy", f"Cost / {targets.questions} Q", f"Latency ({stat})",
            "Targets met", "Verdict")


def budget_rows(fits, targets) -> list[tuple[str, tuple]]:
    rows = []
    for rank, fit in enumerate(fits, start=1):
        cost_text = usd(fit.cost.measured, fit.cost_source)
        latency_text = seconds(fit.latency.measured) + ("*" if fit.latency_low_confidence and fit.latency.measured is not None else "")
        if fit.checks_set == 0:
            verdict = _dim("no targets set")
        elif fit.meets_all:
            verdict = Text("✓ fits", style=f"bold {t.GREEN}")
        else:
            reasons = [{"accuracy": "low accuracy", "cost": "over budget", "latency": "too slow"}[name] for name in fit.failed]
            reasons += [f"{name} unknown" for name in fit.unknown]
            verdict = Text("✗ " + ", ".join(reasons), style=t.RED if fit.failed else t.AMBER)
        rows.append((fit.model, (Text(f"#{rank}", style=f"bold {t.VIOLET if rank == 1 else t.MUTED}"), _bold(fit.model),
                                 str(fit.n_questions),
                                 _budget_cell(fit.accuracy, t.pct_text(fit.accuracy.measured)),
                                 _budget_cell(fit.cost, cost_text), _budget_cell(fit.latency, latency_text),
                                 Text(f"{fit.checks_passed}/{fit.checks_set}", style=t.TEXT), verdict)))
    return rows


def budget_recommendation(model: str | None, reason: str, fits) -> RenderableType:
    if model is None:
        return Text(reason, style=t.MUTED)
    fit = next(fit for fit in fits if fit.model == model)
    colour = t.GREEN if fit.meets_all else t.AMBER
    headline = Text.assemble(("Recommended  " if fit.meets_all else "Closest fit  ", f"bold {t.DIM}"),
                             (f" {model} ", f"bold {t.BG} on {colour}"))
    return Group(headline, Text(reason, style=t.TEXT))


def budget_detail(fit, targets) -> RenderableType:
    """How far each measured value is from its target, for one model."""
    def line(name: str, check, fmt, better: str) -> Text:
        mark, colour = STATUS_MARK[check.status]
        out = Text.assemble((f"  {mark} ", f"bold {colour}"), (f"{name:<14}", f"bold {t.TEXT}"))
        if check.status == "unset":
            return out.append("no target set", style=t.DIM)
        out.append(f"measured {fmt(check.measured) if check.measured is not None else NA}", style=t.TEXT)
        out.append(f"  ·  target {better} {fmt(check.target)}", style=t.MUTED)
        if check.status == "fail":
            out.append(f"  ·  {check.miss * 100:.0f}% off", style=f"bold {t.RED}")
        elif check.status == "pass" and check.target:
            headroom = abs(check.target - check.measured) / check.target
            out.append(f"  ·  {headroom * 100:.0f}% headroom", style=t.GREEN)
        return out

    stat = targets.latency_stat.upper() if targets.latency_stat != "mean" else "mean"
    parts = [Text.assemble((fit.model, f"bold {t.TEXT}"), (f"   {fit.n_questions} questions  ·  reliability "
                                                            f"{t.pct_text(fit.reliability)}", t.MUTED)),
             line("SQL accuracy", fit.accuracy, t.pct_text, "≥"),
             line(f"Cost / {targets.questions} Q", fit.cost, lambda value: f"${value:.4f}", "≤"),
             line(f"Latency {stat}", fit.latency, seconds, "≤")]
    if fit.cost_source in ("estimated", "mixed"):
        parts.append(_dim("  Cost is partly or fully estimated from the price table."))
    if fit.latency_low_confidence:
        parts.append(_dim(f"  * {stat} from too few samples to trust; run more questions or repeats."))
    return Group(*parts)
