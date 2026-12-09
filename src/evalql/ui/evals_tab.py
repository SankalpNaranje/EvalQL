"""Evals tab: set up and run an eval, then read its results in three component tabs (SQL
generator, Answer generator, Overall pipeline) and a Budget fit tab that checks every model
against the cost, latency and accuracy targets the business expects.

This module owns layout, events and run control. What each tab shows comes from the view classes
in ``evalql.ui.eval_views``, built from the summary of the loaded run.
"""
from __future__ import annotations

from rich.console import Group
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import (Button, Checkbox, DataTable, Input, Label, ProgressBar, Select, Static, TabbedContent,
                             TabPane)

from evalql import settings
from evalql.config import BUDGET_TARGETS_PATH
from evalql.evals.datasets.schemas import DIFFICULTIES
from evalql.evals.datasets.store import BUILTIN_ID, DatasetPair, list_datasets
from evalql.evals.reporting.aggregate import PRIMARY_EX, summarize
from evalql.evals.reporting.budget import Targets, assess, load_targets, recommendation, save_targets
from evalql.core.pipeline_config import PipelineConfig
from evalql.evals.runners.orchestrator import (EvalOptions, RunCancelled, RunEstimate, changed_settings, estimate_run,
                                            plan_run, run_evaluation)
from evalql.evals.runners.run_manager import EvalRun, list_runs, open_run, outdated_inputs
from evalql.ui import theme as t
from evalql.ui.dialogs import ConfirmDialog, RunPicker
from evalql.ui.eval_views import (VIEWS, Card, ComponentView, budget_columns, budget_detail, budget_recommendation,
                               budget_rows)
from evalql.ui.config_picker import ConfigPicker, configs_summary

CARDS_PER_ROW = 4
SUITES = (("Golden set", "golden"), ("Security suite", "security"), ("Both", "both"))
NO_KEY = "Add your OpenRouter API key in the Settings tab first."


def _positive_or_blank(value: str) -> bool:
    """Limit and repeats accept blank (the default) or a whole number of at least 1."""
    value = value.strip()
    return not value or (value.isdigit() and int(value) >= 1)


def _field(label: str) -> Vertical:
    field = Vertical(classes="field")
    field.compose_add_child(Label(label, classes="field-label"))
    return field


def _number(text: str) -> float | None:
    """A blank box means "no target"; anything else must be a number of 0 or more."""
    text = text.strip()
    if not text:
        return None
    value = float(text)
    if value < 0:
        raise ValueError("negative")
    return value


class BudgetTab(Vertical):
    """Targets the business expects (cost for N questions, latency, accuracy), and how each model fits."""

    class TargetsChanged(Message):
        def __init__(self, targets: Targets) -> None:
            super().__init__()
            self.targets = targets

    def __init__(self) -> None:
        super().__init__(classes="component")
        self.summary: dict | None = None
        self.fits: list = []
        self.targets = Targets()

    def compose(self) -> ComposeResult:
        yield Static(Text("Not an LLM spending limit: what you expect the system to cost and how fast and accurate "
                          "it must be. Every model in the run is checked against these targets. Leave a box blank "
                          "to skip that target.", style=t.MUTED), classes="caption")
        with Horizontal(classes="eval-controls"):
            with _field("QUESTIONS"):
                yield Input(value="100", type="integer", id="budget-questions")
            with _field("COST BUDGET $"):
                yield Input(placeholder="none", type="number", id="budget-cost")
            with _field("LATENCY ≤ s"):
                yield Input(placeholder="none", type="number", id="budget-latency")
            with _field("LATENCY MEASURE"):
                yield Select([("P95 (end to end)", "p95"), ("P50 (end to end)", "p50"), ("Mean (end to end)", "mean")],
                             value="p95", allow_blank=False, id="budget-stat")
            with _field("MIN SQL ACCURACY %"):
                yield Input(placeholder="none", type="number", id="budget-accuracy")
        recommendation_box = Static(classes="budget-recommendation")
        recommendation_box.border_title = "Recommendation"
        yield recommendation_box
        table = DataTable(classes="compare", cursor_type="row", zebra_stripes=True, id="budget-table")
        table.cursor_foreground_priority = "renderable"
        yield table
        detail = Static(classes="budget-detail")
        detail.border_title = "Against each target"
        yield detail

    def on_mount(self) -> None:
        tips = {"#budget-questions": "How many questions the budget is for, e.g. 100.",
                "#budget-cost": "Most you expect to pay for that many questions: SQL, retries and answer (judge excluded).",
                "#budget-latency": "Slowest acceptable end-to-end time, question to answer.",
                "#budget-stat": "Which latency figure must stay under the target. P95: 19 of 20 questions are faster.",
                "#budget-accuracy": "Lowest acceptable SQL execution accuracy, in percent."}
        for selector, tip in tips.items():
            self.query_one(selector).tooltip = tip

    def set_targets(self, targets: Targets) -> None:
        """Fill the boxes without treating it as an edit."""
        self.targets = targets
        values = {"#budget-questions": str(targets.questions),
                  "#budget-cost": "" if targets.cost_usd is None else f"{targets.cost_usd:g}",
                  "#budget-latency": "" if targets.latency_s is None else f"{targets.latency_s:g}",
                  "#budget-accuracy": "" if targets.min_accuracy is None else f"{targets.min_accuracy * 100:g}"}
        with self.prevent(Input.Changed, Select.Changed):
            for selector, value in values.items():
                self.query_one(selector, Input).value = value
            self.query_one("#budget-stat", Select).value = targets.latency_stat
        self._refresh_view()

    def _read_targets(self) -> Targets | None:
        try:
            questions = self.query_one("#budget-questions", Input).value.strip()
            accuracy = _number(self.query_one("#budget-accuracy", Input).value)
            if accuracy is not None and accuracy > 100:
                raise ValueError("accuracy above 100%")
            if questions and int(questions) < 1:
                raise ValueError("questions below 1")
            return Targets(questions=int(questions) if questions else 100,
                           cost_usd=_number(self.query_one("#budget-cost", Input).value),
                           latency_s=_number(self.query_one("#budget-latency", Input).value),
                           latency_stat=self.query_one("#budget-stat", Select).value,
                           min_accuracy=None if accuracy is None else accuracy / 100)
        except ValueError:
            return None

    @on(Input.Changed, "#budget-questions, #budget-cost, #budget-latency, #budget-accuracy")
    @on(Select.Changed, "#budget-stat")
    def _edited(self) -> None:
        targets = self._read_targets()
        if targets is None:
            self.query_one(".budget-recommendation", Static).update(
                Text("Each box takes a number of 0 or more (accuracy at most 100, questions at least 1).", style=t.AMBER))
            return
        self.targets = targets
        self._refresh_view()
        self.post_message(self.TargetsChanged(targets))

    def show(self, summary: dict | None) -> None:
        self.summary = summary
        self._refresh_view()

    def _refresh_view(self) -> None:
        targets = self.targets
        self.fits = assess(self.summary, targets)
        model, reason = recommendation(self.fits, targets)
        self.query_one(".budget-recommendation", Static).update(budget_recommendation(model, reason, self.fits))
        table = self.query_one("#budget-table", DataTable)
        table.clear(columns=True)
        table.add_columns(*budget_columns(targets))
        for key, cells in budget_rows(self.fits, targets):
            table.add_row(*cells, key=key)
        self._show_detail(self.fits[0] if self.fits else None)

    def _show_detail(self, fit) -> None:
        detail = self.query_one(".budget-detail", Static)
        detail.update(budget_detail(fit, self.targets) if fit else Text("No models to compare yet.", style=t.DIM))

    @on(DataTable.RowHighlighted, "#budget-table")
    def _row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if (fit := next((fit for fit in self.fits if fit.model == event.row_key.value), None)) is not None:
            self._show_detail(fit)


class ComponentTab(Vertical):
    """One component's results: comparison table, metric cards, latency, breakdowns and failures."""

    class ModelSelected(Message):
        def __init__(self, model: str) -> None:
            super().__init__()
            self.model = model

    def __init__(self, view: type[ComponentView]) -> None:
        super().__init__(classes="component")
        self.view = view
        self.model: str | None = None
        self.failures: dict[str, dict] = {}

    def compose(self) -> ComposeResult:
        yield Static(classes="caption")
        compare = DataTable(classes="compare", cursor_type="row", zebra_stripes=True)
        compare.cursor_foreground_priority = "renderable"   # keep green/amber/red on the selected row
        yield compare
        with Grid(classes="card-grid"):
            for _ in range(self.view.n_cards):
                yield Static(classes="metric-card")
        latency = Static(classes="latency")
        latency.border_title = "Latency"
        yield latency
        if self.view.n_breakdowns:
            with Horizontal(classes="breakdowns"):
                for _ in range(self.view.n_breakdowns):
                    yield Static(classes="breakdown")
        with Horizontal(classes="inspect"):
            failures = DataTable(classes="failures", cursor_type="row", zebra_stripes=True)
            failures.border_title = "Failures"
            failures.cursor_foreground_priority = "renderable"
            yield failures
            with VerticalScroll(classes="detail-scroll"):
                yield Static(classes="detail")

    def on_mount(self) -> None:
        self.query_one(".compare", DataTable).add_columns(*self.view.columns)
        self.query_one(".failures", DataTable).add_columns(*self.view.failure_columns)

    def show(self, summary: dict | None, results: list[dict], selected: str | None) -> list[str]:
        """Render for the shared model selection; returns the models this tab lists."""
        table = self.query_one(".compare", DataTable)
        table.clear()
        rows = self.view.rows(summary)
        for model, cells in rows:
            table.add_row(*cells, key=model)
        keys = [model for model, _ in rows]
        self.model = selected if selected in keys else keys[0] if keys else None
        if self.model:
            table.move_cursor(row=keys.index(self.model), animate=False)
        self._render_model(summary, results)
        return keys

    def _render_model(self, summary: dict | None, results: list[dict]) -> None:
        view, model = self.view, self.model
        caption = self.query_one(".caption", Static)
        text = view.caption(summary, model)
        caption.display = bool(text and text.plain)
        caption.update(text or "")
        for widget, card in zip(self.query(".metric-card").results(Static), view.cards(summary, model)):
            self._fill_card(widget, card)
        self.query_one(".latency", Static).update(view.latency(summary, model))
        for widget, renderable in zip(self.query(".breakdown").results(Static), view.breakdowns(summary, model)):
            widget.update(renderable)
        self._render_failures(results)

    @staticmethod
    def _fill_card(widget: Static, card: Card) -> None:
        widget.border_title = card.title
        widget.styles.border = ("round", card.border)
        widget.update(Group(card.body, Text(card.tip, style=f"italic {t.DIM}")))

    def _render_failures(self, results: list[dict]) -> None:
        table = self.query_one(".failures", DataTable)
        table.clear()
        self.failures.clear()
        detail = self.query_one(".detail", Static)
        if self.model is None:
            detail.update(Text("Run an eval or load a previous run.", style=t.DIM))
            return
        for item in results:
            if self.view.is_failure(item, self.model):
                key = item.get("key") or f"{item.get('item_id')}|{len(self.failures)}"
                self.failures[key] = item
                table.add_row(*self.view.failure_cells(item), key=key)
        if self.failures:
            detail.update(Text(f"{len(self.failures)} failure(s). Select one to see why.", style=t.MUTED))
        else:
            detail.update(Text(f"✓ No failures for {self.model}.", style=f"bold {t.GREEN}"))

    @on(DataTable.RowHighlighted, ".compare")
    def _compare_highlighted(self, event: DataTable.RowHighlighted) -> None:
        # Only a user's move selects a model; cursor moves made while rendering keep the shared selection.
        if event.data_table.has_focus and event.row_key.value:
            self.post_message(self.ModelSelected(event.row_key.value))

    @on(DataTable.RowHighlighted, ".failures")
    def _failure_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if (item := self.failures.get(event.row_key.value)) is not None:
            self.query_one(".detail", Static).update(self.view.failure_detail(item))


class EvalsPane(VerticalScroll):
    """Run controls on top, the three component tabs below."""

    DEFAULT_CSS = f"""
    EvalsPane {{ height: 1fr; padding-right: 1; scrollbar-size-vertical: 1; }}
    #eval-setup {{ margin-bottom: 1; }}
    .eval-controls {{ height: auto; margin-bottom: 1; }}
    .field {{ width: auto; height: auto; margin-right: 2; }}
    .field-label {{ color: {t.DIM}; text-style: bold; padding-left: 1; }}
    .field Button {{ margin-left: 0; }}
    .field Select {{ width: 24; }}
    .field #eval-source {{ width: 40; }}
    .field Input {{ width: 12; }}
    .eval-controls Checkbox {{ margin-right: 2; background: {t.SURFACE}; border: none; padding: 0 1; }}
    .eval-controls Checkbox:focus {{ background: {t.SURFACE_2}; }}
    .eval-controls > Button {{ margin-left: 0; margin-right: 1; }}
    #eval-progress-row {{ height: 1; }}
    #eval-model-summary {{ width: auto; color: {t.MUTED}; margin-right: 3; }}
    #eval-progress {{ width: 44; }}
    #eval-progress Bar > .bar--bar {{ color: {t.VIOLET}; background: {t.BORDER}; }}
    #eval-progress Bar > .bar--complete {{ color: {t.GREEN}; }}
    #eval-status {{ height: auto; color: {t.TEAL}; margin-top: 1; }}

    #eval-tabs {{ height: auto; }}
    #eval-tabs > ContentSwitcher {{ height: auto; }}
    #eval-tabs TabPane {{ height: auto; padding: 1 1 0 1; }}
    .component {{ height: auto; }}
    .component > * {{ margin-bottom: 2; }}
    .caption {{ height: auto; margin-bottom: 1; }}
    .compare {{ height: auto; max-height: 10; background: {t.SURFACE}; }}
    DataTable > .datatable--header {{ background: {t.SURFACE_2}; color: {t.BLUE}; text-style: bold; }}
    DataTable > .datatable--cursor {{ background: {t.BORDER}; text-style: bold; }}
    DataTable > .datatable--even-row {{ background: {t.BG}; }}
    .card-grid {{ grid-size: {CARDS_PER_ROW}; grid-rows: auto; grid-gutter: 1 2; height: auto; }}
    .metric-card {{ border: round {t.BORDER}; border-title-color: {t.TEXT}; border-title-style: bold;
                    background: {t.BG}; padding: 0 1; height: 100%; }}
    .latency {{ height: auto; padding: 1 2; border: round {t.BORDER}; background: {t.BG};
                border-title-color: {t.TEXT}; border-title-style: bold; }}
    .budget-recommendation, .budget-detail {{ height: auto; padding: 1 2; border: round {t.BORDER}; background: {t.BG};
                                               border-title-color: {t.TEXT}; border-title-style: bold; }}
    .breakdowns {{ height: auto; }}
    .breakdown {{ width: 1fr; height: auto; padding: 0 1; }}
    .inspect {{ height: 24; }}
    .failures {{ width: 2fr; height: 1fr; border: round {t.BORDER}; background: {t.BG};
                 border-title-color: {t.TEXT}; border-title-style: bold; }}
    .detail-scroll {{ width: 3fr; height: 1fr; border: round {t.BORDER}; padding: 0 1; background: {t.BG}; margin-left: 2; }}
    """

    def __init__(self) -> None:
        super().__init__()
        self.configs: tuple[PipelineConfig, ...] = (PipelineConfig.single(next(iter(settings.model_registry()))),)
        self.datasets: dict[str, DatasetPair] = {}
        self.results: list[dict] = []
        self.run: EvalRun | None = None
        self.summary: dict | None = None
        self.selected_model: str | None = None
        self.running = False
        self.run_outdated: list[str] = []   # what the loaded run used that differs from today's files

    # --- layout ---------------------------------------------------------------------------
    _field = staticmethod(_field)

    def compose(self) -> ComposeResult:
        setup = Vertical(id="eval-setup", classes="panel")
        setup.border_title = "Run an eval"
        setup.styles.padding = (1, 2)   # inline: the app's .panel rule outranks this widget's DEFAULT_CSS
        with setup:
            with Horizontal(classes="eval-controls"):
                with self._field("CONFIGURATIONS"):
                    yield Button("⚙ SQL → answer…", id="eval-configs")
                with self._field("DATASETS"):
                    yield Select([], prompt="No datasets: upload one", id="eval-source")
                with self._field("SUITE"):
                    yield Select(SUITES, value="golden", allow_blank=False, id="eval-dataset")
                with self._field("JUDGE"):
                    yield Select(self._judge_options(), value=settings.default_judge_model(), allow_blank=False,
                                 id="eval-judge")
                with self._field("DIFFICULTY"):
                    yield Select([(level.replace("_", " "), level) for level in DIFFICULTIES],
                                 prompt="All", id="eval-difficulty")
                with self._field("LIMIT"):
                    yield Input(placeholder="all", type="integer", id="eval-limit")
                with self._field("REPEATS"):
                    yield Input(value="1", placeholder="1", type="integer", id="eval-repeats")
            with Horizontal(classes="eval-controls"):
                yield Checkbox("Paraphrases", value=True, id="eval-paraphrases")
                yield Checkbox("Reviewed only", id="eval-reviewed")
            with Horizontal(classes="eval-controls"):
                yield Button("▶ Run eval", id="eval-run", variant="primary")
                yield Button("↻ Resume", id="eval-resume", disabled=True)
                yield Button("⟲ Load previous run", id="eval-load")
            with Horizontal(id="eval-progress-row"):
                yield Static(id="eval-model-summary")
                yield ProgressBar(id="eval-progress", show_eta=False)
            yield Static("● Ready", id="eval-status")

        with TabbedContent(id="eval-tabs"):
            for view in VIEWS:
                with TabPane(view.title, id=f"eval-tab-{view.key}"):
                    yield ComponentTab(view)
            with TabPane("Budget fit", id="eval-tab-budget"):
                yield BudgetTab()

    def on_mount(self) -> None:
        tooltips = {
            "#eval-source": "Dataset pair to run on: the built-in files or one uploaded in the Datasets tab.",
            "#eval-dataset": "Which part of the dataset to run: golden questions, security attacks, or both.",
            "#eval-judge": "LLM that grades each answer for faithfulness and correctness.",
            "#eval-paraphrases": "Also ask reworded versions of each question.",
            "#eval-reviewed": "Only use golden questions a human has reviewed.",
            "#eval-limit": "Run only the first N questions (blank = all).",
            "#eval-repeats": "Ask each question N times to measure consistency.",
        }
        for selector, tip in tooltips.items():
            self.query_one(selector).tooltip = tip
        self.refresh_datasets()
        self._refresh_model_summary()
        self._refresh_buttons()
        if targets := load_targets(BUDGET_TARGETS_PATH):
            self.query_one(BudgetTab).set_targets(targets)
        if runs := list_runs():
            self._load_run(runs[0]["run_id"], latest=True)
        else:
            self._refresh_tabs()

    # --- datasets and settings changed in their own tabs ---------------------------------------
    @staticmethod
    def _judge_options() -> list[tuple[str, str]]:
        return [(label, label) for label in settings.model_registry()]

    def refresh_datasets(self) -> None:
        """Reload the DATASETS dropdown, keeping the current choice when it still exists."""
        select = self.query_one("#eval-source", Select)
        previous = select.value
        self.datasets = {pair.id: pair for pair in list_datasets()}
        with self.prevent(Select.Changed):
            select.set_options([(pair.label, pair.id) for pair in self.datasets.values()])
            chosen = previous if previous in self.datasets else BUILTIN_ID if BUILTIN_ID in self.datasets \
                else next(iter(self.datasets), None)
            if chosen is not None:
                select.value = chosen
        self._refresh_buttons()

    def refresh_settings(self) -> None:
        """Follow a registry change: rebuild the judge list and drop configurations using removed models."""
        registry = settings.model_registry()
        judge = self.query_one("#eval-judge", Select)
        previous = judge.value
        with self.prevent(Select.Changed):
            judge.set_options(self._judge_options())
            judge.value = previous if previous in registry else settings.default_judge_model()
        self.configs = tuple(config for config in self.configs
                             if all(label in registry for label in config.model_labels))
        self._refresh_model_summary()
        self._refresh_buttons()

    def _selected_dataset(self) -> DatasetPair | None:
        value = self.query_one("#eval-source", Select).value
        return self.datasets.get(value) if isinstance(value, str) else None

    # --- header lines -----------------------------------------------------------------------
    def _refresh_model_summary(self) -> None:
        self.query_one("#eval-model-summary", Static).update(configs_summary("Configurations", self.configs))

    def _set_status(self, message: str, colour: str = t.TEAL) -> None:
        self.query_one("#eval-status", Static).update(Text(f"● {message}", style=colour))

    def _set_running(self, running: bool) -> None:
        self.running = running
        self._refresh_buttons()

    def _run_blocker(self) -> str | None:
        """Why ▶ Run eval cannot start yet, or None when everything it needs is filled in."""
        if not settings.api_key():
            return NO_KEY
        if not self.configs:
            return "Add at least one configuration first."
        if (dataset := self._selected_dataset()) is None:
            return "Choose a dataset first (upload one in the Datasets tab)."
        if not dataset.supports(self.query_one("#eval-dataset", Select).value):
            missing = "golden" if dataset.golden_path is None else "security"
            return f"{dataset.name} has no {missing} file: choose another SUITE or dataset."
        if not _positive_or_blank(self.query_one("#eval-limit", Input).value):
            return "Limit must be a whole number of 1 or more, or blank for all."
        if not _positive_or_blank(self.query_one("#eval-repeats", Input).value):
            return "Repeats must be a whole number of 1 or more."
        return None

    def _resume_blocker(self) -> str | None:
        if self.run is None:
            return "Load a run first."
        if not settings.api_key():
            return NO_KEY
        if any(item.endswith(" set") for item in self.run_outdated):
            return "The dataset changed since this run, so it cannot be resumed. Start a new run."
        if changed := changed_settings(self.run.config()):
            return f"The {', '.join(changed)} changed since this run, so it cannot be resumed. Start a new run."
        if not self.run.has_work_left():
            return "This run is complete: nothing left to resume."
        return None

    def _refresh_buttons(self) -> None:
        """Enable each button only when what it needs is there; its tooltip says what is missing."""
        rules = {
            "#eval-run": (self._run_blocker(), "Estimate the cost, then run the eval."),
            "#eval-resume": (self._resume_blocker(), "Finish the unfinished or failed items of this run."),
            "#eval-load": (None if list_runs() else "No runs saved yet.", "Show an earlier run."),
        }
        for selector, (blocker, help_text) in rules.items():
            button = self.query_one(selector, Button)
            button.disabled = self.running or blocker is not None
            button.tooltip = "Wait for the current run to finish." if self.running else blocker or help_text

    @on(Input.Changed, "#eval-limit, #eval-repeats")
    @on(Select.Changed, "#eval-source")
    def _inputs_changed(self) -> None:
        self._refresh_buttons()

    @on(Select.Changed, "#eval-dataset")
    def _dataset_changed(self, event: Select.Changed) -> None:
        self.query_one("#eval-judge", Select).disabled = event.value == "security"   # only golden answers are judged
        self._refresh_buttons()

    # --- configurations ------------------------------------------------------------------------
    @on(Button.Pressed, "#eval-configs")
    def pick_configs(self) -> None:
        self.app.push_screen(ConfigPicker(self.configs), self._configs_picked)

    def _configs_picked(self, chosen: tuple[PipelineConfig, ...] | None) -> None:
        if chosen is not None:
            self.configs = chosen
            self._refresh_model_summary()
            self._refresh_buttons()

    # --- starting a run ---------------------------------------------------------------------
    def _options(self) -> EvalOptions:
        difficulty = self.query_one("#eval-difficulty", Select).value
        limit = self.query_one("#eval-limit", Input).value.strip()
        repeats = self.query_one("#eval-repeats", Input).value.strip()
        return EvalOptions(
            configs=self.configs,
            dataset=self.query_one("#eval-dataset", Select).value,
            dataset_id=self._selected_dataset().id,
            difficulty=difficulty if isinstance(difficulty, str) else None,
            limit=int(limit) if limit else None,
            repeats=max(1, int(repeats)) if repeats else 1,
            include_paraphrases=self.query_one("#eval-paraphrases", Checkbox).value,
            reviewed_only=self.query_one("#eval-reviewed", Checkbox).value,
            stop_after="answer",   # golden questions run the same flow as the Chat tab
            judge_model=self.query_one("#eval-judge", Select).value,
        )

    @on(Button.Pressed, "#eval-run")
    def start_run(self) -> None:
        if self.running:
            return
        if blocker := self._run_blocker():
            self._set_status(blocker, t.AMBER)
            return
        self._set_running(True)
        self._set_status("Estimating cost…", t.AMBER)
        self.estimate(self._options())

    @work(thread=True, exclusive=True, group="evals")
    def estimate(self, options: EvalOptions) -> None:
        try:
            estimate = estimate_run(plan_run(options))
        except Exception as error:
            self.app.call_from_thread(self._finish, None, f"Cannot start: {error}", t.RED)
            return
        self.app.call_from_thread(self._confirm_and_start, options, estimate)

    def _confirm_and_start(self, options: EvalOptions, estimate: RunEstimate) -> None:
        if not estimate.needs_confirmation:
            self._begin(options, None, estimate.describe())
            return
        message = f"Estimated {estimate.describe()}. That is above the ${estimate.limit_usd:.2f} limit."
        self.app.push_screen(ConfirmDialog("Confirm eval cost", message, "Run anyway"),
                             lambda confirmed: self._begin(options, None, estimate.describe()) if confirmed
                             else self._finish(None, "Run cancelled."))

    @on(Button.Pressed, "#eval-resume")
    def resume_run(self) -> None:
        if not self.running and self._resume_blocker() is None:
            self._set_running(True)
            self._begin(None, self.run.run_id, f"Resuming {self.run.run_id}")

    def _begin(self, options: EvalOptions | None, resume_run_id: str | None, message: str) -> None:
        if resume_run_id is None:
            self.results.clear()
            self.run = None
        self.query_one("#eval-progress", ProgressBar).update(total=None, progress=0)
        self._set_status(message, t.AMBER)
        self._refresh_tabs()
        self.execute(options, resume_run_id)

    @work(thread=True, exclusive=True, group="evals")
    def execute(self, options: EvalOptions | None, resume_run_id: str | None) -> None:
        """Runs off the UI thread; any exception is reported instead of closing the app."""
        def progress(item: dict, done: int, total: int) -> None:
            self.app.call_from_thread(self._add_result, item, done, total)

        try:
            run = run_evaluation(options, progress, confirm=lambda estimate: True, resume_run_id=resume_run_id)
            self.app.call_from_thread(self._finish, run, f"Done. Report: {run.report_path}")
        except RunCancelled as cancelled:
            self.app.call_from_thread(self._finish, None, str(cancelled))
        except Exception as error:
            self.app.call_from_thread(self._finish, None, f"Run failed: {error}", t.RED)

    def _add_result(self, item: dict, done: int, total: int) -> None:
        if self.run is None and item.get("run_id"):
            self.run = open_run(item["run_id"])
            self._save_targets(self.query_one(BudgetTab).targets)   # the new run keeps the targets it was run with
        self.results.append(item)
        self.query_one("#eval-progress", ProgressBar).update(total=total, progress=done)
        golden = [result for result in self.results if result.get("kind") == "golden"]
        running = (f"  ·  SQL accuracy so far {t.pct_text(sum(r['scores'][PRIMARY_EX] for r in golden) / len(golden))}"
                   if golden else "")
        self._set_status(f"{done}/{total} done{running}", t.AMBER)
        self._refresh_tabs()

    def _finish(self, run: EvalRun | None, message: str, colour: str = t.TEAL) -> None:
        if run is not None:
            self.run, self.run_outdated = run, outdated_inputs(run.config())
            self.results = run.load_results()   # the stored file is the source of truth once the run ends
            self._refresh_tabs()
        self._set_running(False)
        self._set_status(message, colour)

    # --- previous runs -----------------------------------------------------------
    @on(Button.Pressed, "#eval-load")
    def load_previous(self) -> None:
        if not self.running:
            self.app.push_screen(RunPicker(list_runs()), self._load_run)

    def _load_run(self, run_id: str | None, latest: bool = False) -> None:
        if not run_id:
            return
        run = open_run(run_id)
        try:
            results = run.load_results()
        except Exception as error:
            self._set_status(f"Could not load {run_id}: {error}", t.RED)
            return
        self.run, self.results, self.selected_model = run, results, None
        if targets := load_targets(run.targets_path):
            self.query_one(BudgetTab).set_targets(targets)
        self.run_outdated = outdated_inputs(run.config())
        self.query_one("#eval-progress", ProgressBar).update(total=max(len(results), 1), progress=len(results))
        self._refresh_tabs()
        self._set_running(False)
        message = f"{'Showing the latest run' if latest else 'Loaded'} {run_id} ({len(results)} results)."
        if self.run_outdated:
            self._set_status(f"{message} Outdated: it used an older {', '.join(self.run_outdated)}.", t.AMBER)
        else:
            self._set_status(message)

    # --- budget targets ----------------------------------------------------------------------------
    @on(BudgetTab.TargetsChanged)
    def _targets_changed(self, event: BudgetTab.TargetsChanged) -> None:
        self._save_targets(event.targets)

    def _save_targets(self, targets: Targets) -> None:
        """Remember the targets for next time, and with the loaded run so it reopens with them."""
        try:
            save_targets(BUDGET_TARGETS_PATH, targets)
            if self.run is not None:
                save_targets(self.run.targets_path, targets)
        except OSError as error:
            self._set_status(f"Could not save the budget targets: {error}", t.RED)

    # --- rendering ---------------------------------------------------------------------------------
    def _refresh_tabs(self) -> None:
        """Recompute the summary from the current results and refresh every component tab."""
        self.summary = summarize(self.results, scope="all", details=False)   # score every question the run asked
        listed = [tab.show(self.summary, self.results, self.selected_model) for tab in self.query(ComponentTab)]
        self.query_one(BudgetTab).show(self.summary)
        if not any(self.selected_model in keys for keys in listed):
            self.selected_model = next((keys[0] for keys in listed if keys), None)

    @on(ComponentTab.ModelSelected)
    def _model_selected(self, event: ComponentTab.ModelSelected) -> None:
        if event.model != self.selected_model:
            self.selected_model = event.model
            self._refresh_tabs()
