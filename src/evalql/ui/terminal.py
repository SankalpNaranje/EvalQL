"""EvalQL: a multi-model Text-to-SQL chat and evaluation terminal."""
from __future__ import annotations

from rich.console import Group
from rich.panel import Panel
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.theme import Theme
from textual.widgets import Button, Footer, Input, Static, TabbedContent, TabPane

from evalql import settings
from evalql.config import PROVIDER_STATS
from evalql.core.pipeline import answer_question
from evalql.core.pipeline_config import PipelineConfig
from evalql.infrastructure.provider_stats import attach_provider_stats
from evalql.evals.scorers.performance import billed_by_openrouter
from evalql.ui import theme as t
from evalql.ui.config_picker import ConfigPicker, configs_summary
from evalql.ui.datasets_tab import DatasetsPane
from evalql.ui.evals_tab import EvalsPane
from evalql.ui.settings_tab import SettingsPane

AURORA = Theme(
    name="aurora", dark=True,
    primary=t.VIOLET, secondary=t.TEAL, accent=t.PINK,
    warning=t.AMBER, error=t.RED, success=t.GREEN,
    background=t.BG, surface=t.SURFACE, panel=t.SURFACE_2, foreground=t.TEXT,
)

EXAMPLES = (
    "How many products are size XL?",
    "Top 5 customers by total order value",
    "Average order value per month",
)
ROWS_SHOWN = 20      # rows listed in a chat answer's analysis
COMPACT_HEIGHT = 34   # below this many rows the big wordmark collapses to one line
TAB_FOCUS = {"chat": "#question", "evals": "#eval-run", "datasets": "#upload-name", "settings": "#api-key"}


class EvalQLApp(App):
    """Interactive comparison workspace; every run is logged for future evals."""

    TITLE = "EvalQL"
    SUB_TITLE = "Chat and Eval"
    BINDINGS = [("ctrl+p", "pick_configs", "Configurations"), ("ctrl+enter", "run_query", "Run"),
                ("f1", "show_tab('chat')", "Chat"), ("f2", "show_tab('evals')", "Evals"),
                ("f3", "show_tab('datasets')", "Datasets"), ("f4", "show_tab('settings')", "Settings")]
    CSS = f"""
    Screen {{ background: {t.BG}; color: {t.TEXT}; }}
    Footer {{ background: {t.SURFACE}; }}

    /* ---------- hero ---------- */
    #hero {{ height: auto; padding: 1 3 0 3; margin-bottom: 1; background: {t.BG}; }}
    #hero-art {{ width: auto; height: 6; margin-right: 4; }}
    #hero-mini {{ display: none; width: auto; height: 1; margin-right: 3; }}
    #hero-copy {{ width: 1fr; height: auto; padding-top: 0; }}
    .-compact #hero {{ padding: 0 2; }}
    .-compact #hero-art {{ display: none; }}
    .-compact #hero-mini {{ display: block; }}
    .-compact #hero-copy {{ height: 1; }}
    .-compact #hero-copy .hero-extra {{ display: none; }}

    /* ---------- tabs ---------- */
    Screen > TabbedContent {{ height: 1fr; }}
    Screen > TabbedContent > ContentSwitcher {{ height: 1fr; }}
    #evals, #datasets, #settings {{ height: 1fr; }}
    Tabs {{ background: {t.BG}; margin: 0 2; }}
    Tab {{ color: {t.MUTED}; padding: 0 2; }}
    Tab.-active {{ color: {t.TEXT}; text-style: bold; }}
    Tab:hover {{ color: {t.TEXT}; }}
    Underline > .underline--bar {{ color: {t.VIOLET}; background: {t.BORDER}; }}
    TabPane {{ padding: 1 2 0 2; }}

    /* ---------- shared controls ---------- */
    Button {{ margin-left: 1; min-width: 12; height: 3; border: none; background: {t.SURFACE_2}; color: {t.TEXT}; text-style: bold; }}
    Button:hover {{ background: {t.BORDER}; }}
    Button:focus {{ background: {t.BORDER}; text-style: bold underline; }}
    Button.-primary:focus {{ background: {t.PINK}; }}
    Button.-primary {{ background: {t.VIOLET}; color: {t.BG}; border: none; }}
    Button.-primary:hover {{ background: {t.PINK}; }}
    Button:disabled {{ background: {t.SURFACE}; color: {t.DIM}; }}
    Input {{ border: round {t.BORDER}; background: {t.SURFACE}; height: 3; }}
    Input:focus {{ border: round {t.VIOLET}; }}
    .panel {{ border: round {t.BORDER}; border-title-color: {t.VIOLET}; border-title-style: bold;
              border-subtitle-color: {t.DIM}; background: {t.SURFACE}; padding: 0 1; height: auto; }}
    .muted {{ color: {t.MUTED}; }}

    /* ---------- chat ---------- */
    #chat-shell {{ height: 1fr; }}
    #composer {{ height: auto; padding: 1 1 0 1; }}
    #composer Input {{ width: 1fr; }}
    #composer Button {{ margin-top: 0; }}
    #chat-meta {{ height: auto; margin: 1 1 0 1; }}
    #model-summary {{ width: 1fr; color: {t.MUTED}; }}
    #status {{ width: 2fr; height: auto; color: {t.TEAL}; text-align: right; }}
    #examples {{ height: auto; margin: 1 0 0 0; }}
    #examples Button {{ background: {t.SURFACE}; color: {t.BLUE}; text-style: none; min-width: 10; height: 1; }}
    #examples Button:hover {{ background: {t.SURFACE_2}; color: {t.TEXT}; }}
    #examples-label {{ width: auto; color: {t.DIM}; margin-left: 2; }}
    #results {{ height: 1fr; margin-top: 1; border: round {t.BORDER}; border-title-color: {t.VIOLET};
                border-title-style: bold; padding: 1 2; background: {t.SURFACE}; }}
    #empty-state {{ color: {t.MUTED}; }}
    .result-card {{ margin-bottom: 1; }}

    /* ---------- dialogs ---------- */
    ModalScreen {{ align: center middle; background: rgba(5, 4, 12, 0.75); }}
    #config-dialog {{ width: 110; max-width: 95%; height: auto; max-height: 90%; padding: 1 2; border: round {t.VIOLET};
                      background: {t.SURFACE}; }}
    #pair-row {{ height: auto; margin-top: 1; }}
    #pair-row .field {{ width: auto; height: auto; margin-right: 2; }}
    #pair-row .field-label {{ color: {t.DIM}; text-style: bold; padding-left: 1; }}
    #pair-row Select {{ width: 36; }}
    #pair-row Button {{ margin-top: 1; }}
    #pair-list {{ height: 10; margin: 1 0 0 0; border: round {t.BORDER}; background: {t.BG}; }}
    #file-dialog {{ width: 100; max-width: 95%; height: 90%; padding: 1 2; border: round {t.VIOLET}; background: {t.SURFACE}; }}
    #file-root-row {{ height: auto; }}
    #file-root {{ width: 1fr; }}
    #file-tree {{ height: 1fr; margin: 1 0; border: round {t.BORDER}; background: {t.BG}; }}
    #file-hint {{ height: auto; margin-bottom: 1; }}
    #model-dialog {{ width: 70; max-width: 92%; height: auto; max-height: 90%; padding: 1 2; border: round {t.VIOLET};
                     background: {t.SURFACE}; }}
    .dialog-title {{ text-style: bold; color: {t.TEXT}; margin-bottom: 1; }}
    SelectionList {{ height: 16; margin: 1 0; border: round {t.BORDER}; background: {t.BG}; }}
    #run-options {{ height: 14; margin: 1 0; border: round {t.BORDER}; background: {t.BG}; }}
    .dialog-actions {{ height: auto; align: right middle; }}
    """

    def __init__(self) -> None:
        super().__init__()
        self.configs: tuple[PipelineConfig, ...] = (PipelineConfig.single(next(iter(settings.model_registry()))),)
        self.running = False

    # --- layout ---------------------------------------------------------------------------
    def compose(self) -> ComposeResult:
        with Horizontal(id="hero"):
            yield Static(t.banner(), id="hero-art")
            yield Static(t.gradient_text("◆ EvalQL"), id="hero-mini")
            with Vertical(id="hero-copy"):
                yield Static(self._tagline())
                yield Static(Text("Ask your database questions in plain English, compare models side by side,\n"
                                  "and score every generated query for accuracy, safety and speed.", style=t.MUTED),
                             classes="hero-extra")
                yield Static(self._chips(), classes="hero-extra")
        with TabbedContent(initial="chat"):
            with TabPane("Chat", id="chat"):
                with Vertical(id="chat-shell"):
                    composer = Vertical(classes="panel")
                    composer.border_title = "Ask a question"
                    composer.border_subtitle = "Enter to run · Ctrl+P to choose configurations"
                    with composer:
                        with Horizontal(id="composer"):
                            yield Input(placeholder="e.g. Which 5 products sold the most units last year?", id="question")
                            yield Button("⚙ Configs", id="configs")
                            yield Button("▶ Run", id="run", variant="primary")
                            yield Button("✕ Clear", id="clear")
                        with Horizontal(id="examples"):
                            yield Static("Try:", id="examples-label")
                            for index, example in enumerate(EXAMPLES):
                                yield Button(f"“{example}”", id=f"example-{index}")
                        with Horizontal(id="chat-meta"):
                            yield Static(id="model-summary")
                            yield Static(self._initial_status(), id="status")
                    results = VerticalScroll(id="results")
                    results.border_title = "Answers"
                    with results:
                        yield Static(self._empty_state(), id="empty-state")
            with TabPane("Evals", id="evals"):
                yield EvalsPane()
            with TabPane("Datasets", id="datasets"):
                yield DatasetsPane()
            with TabPane("Settings", id="settings"):
                yield SettingsPane(is_busy=self._busy)
        yield Footer()

    @staticmethod
    def _tagline() -> Text:
        line = t.gradient_text("Text-to-SQL, measured.")
        line.append("   chat · compare · evaluate", style=t.DIM)
        return line

    @staticmethod
    def _chips() -> Text:
        chips = Text()
        for label, colour in (("F1 Chat", t.VIOLET), ("F2 Evals", t.PINK), ("F3 Datasets", t.BLUE),
                              ("F4 Settings", t.AMBER), ("Ctrl+P Configurations", t.TEAL)):
            chips.append(f" {label} ", style=f"bold {t.BG} on {colour}")
            chips.append("  ")
        return chips

    @staticmethod
    def _empty_state() -> Group:
        steps = Text()
        for number, (title, body) in enumerate((
                ("Ask", "Type a question about your data. The database schema is sent to every model automatically."),
                ("Compare", "Add configurations with ⚙ Configs: a model for the SQL and a model for the answer\n"
                            "      (the same or a lighter one). Each answers the same question independently."),
                ("Read the result", "Each model shows its plain-English answer, the SQL it wrote, the rows it returned,\n"
                                    "      its input / output tokens, cost, and where the time went: each step, the\n"
                                    "      provider that served it and OpenRouter's own timings."),
        ), start=1):
            steps.append(f"  {number}  ", style=f"bold {t.BG} on {t.gradient_color((number - 1) / 2)}")
            steps.append(f"  {title}\n", style=f"bold {t.TEXT}")
            steps.append(f"      {body}\n\n", style=t.MUTED)
        return Group(Text("No answers yet.\n", style=f"bold {t.TEXT}"), steps)

    def on_mount(self) -> None:
        self.register_theme(AURORA)
        self.theme = "aurora"
        self._refresh_model_summary()
        self._refresh_chat_buttons()
        self._apply_compact(self.size.height)
        self.query_one("#question", Input).focus()

    def on_resize(self, event: events.Resize) -> None:
        self._apply_compact(event.size.height)

    def _apply_compact(self, height: int) -> None:
        self.screen.set_class(height < COMPACT_HEIGHT, "-compact")

    def _initial_status(self) -> Text:
        if settings.api_key():
            return Text("● Ready", style=t.TEAL)
        return Text("● Add your OpenRouter API key in the Settings tab (F4) before running a question.", style=t.AMBER)

    def _busy(self) -> bool:
        """A chat question or an eval is running."""
        return self.running or self.query_one(EvalsPane).running

    def _refresh_model_summary(self) -> None:
        self.query_one("#model-summary", Static).update(configs_summary("Comparing", self.configs))

    def _run_blocker(self) -> str | None:
        """Why ▶ Run cannot start yet, or None when the question and configurations are there."""
        if not settings.api_key():
            return "Add your OpenRouter API key in the Settings tab first."
        if not self.query_one("#question", Input).value.strip():
            return "Type a question first."
        if not self.configs:
            return "Add at least one configuration first."
        return None

    def _refresh_chat_buttons(self) -> None:
        """Run needs a question and a configuration; Clear needs something to clear. Both wait for a running question."""
        run, clear = self.query_one("#run", Button), self.query_one("#clear", Button)
        blocker = self._run_blocker()
        run.disabled = self.running or blocker is not None
        run.tooltip = "Wait for the current question to finish." if self.running else blocker or "Ask every configuration."
        has_content = bool(self.query_one("#question", Input).value) or bool(self.query("#results .result-card"))
        clear.disabled = self.running or not has_content
        clear.tooltip = ("Wait for the current question to finish." if self.running
                         else "Clear the question and the answers." if has_content else "Nothing to clear yet.")

    @on(Input.Changed, "#question")
    def _question_changed(self) -> None:
        self._refresh_chat_buttons()

    def _set_status(self, message: str, colour: str = t.TEAL) -> None:
        """Update status from the UI thread (including worker callbacks)."""
        self.query_one("#status", Static).update(Text(f"● {message}", style=colour))

    # --- actions --------------------------------------------------------------------------
    def action_show_tab(self, tab: str) -> None:
        """Switch tabs and move focus into the new tab (otherwise focus pulls the old tab back)."""
        self.query_one(TabbedContent).active = tab
        self.query_one(TAB_FOCUS[tab]).focus()

    # --- changes made in the Datasets and Settings tabs ---------------------------------------
    @on(DatasetsPane.Changed)
    def _datasets_changed(self) -> None:
        self.query_one(EvalsPane).refresh_datasets()

    @on(SettingsPane.Changed)
    def _settings_changed(self) -> None:
        """Drop configurations whose models were removed and re-check what Run needs."""
        registry = settings.model_registry()
        kept = tuple(config for config in self.configs if all(label in registry for label in config.model_labels))
        self.configs = kept or (PipelineConfig.single(next(iter(registry))),)
        self._refresh_model_summary()
        self._refresh_chat_buttons()
        if not self.running:
            self.query_one("#status", Static).update(self._initial_status())
        self.query_one(EvalsPane).refresh_settings()

    def action_pick_configs(self) -> None:
        self.push_screen(ConfigPicker(self.configs), self._configs_picked)

    def _configs_picked(self, chosen: tuple[PipelineConfig, ...] | None) -> None:
        if chosen is not None:
            self.configs = chosen
            self._refresh_model_summary()
            self._refresh_chat_buttons()

    @on(Button.Pressed, "#configs")
    def open_config_picker(self) -> None:
        self.action_pick_configs()

    @on(Button.Pressed, "#examples Button")
    def use_example(self, event: Button.Pressed) -> None:
        question = self.query_one("#question", Input)
        question.value = EXAMPLES[int(event.button.id.rsplit("-", 1)[1])]
        question.focus()

    @on(Button.Pressed, "#clear")
    def clear_chat(self) -> None:
        if self.running:
            return
        self.query_one("#question", Input).value = ""
        results = self.query_one("#results", VerticalScroll)
        results.remove_children()
        results.mount(Static(self._empty_state(), id="empty-state"))
        self.query_one("#status", Static).update(self._initial_status())
        self._refresh_chat_buttons()
        self.query_one("#question", Input).focus()

    @on(Button.Pressed, "#run")
    @on(Input.Submitted, "#question")
    def submit_question(self) -> None:
        self.action_run_query()

    def action_run_query(self) -> None:
        if self.running:
            return
        question = self.query_one("#question", Input).value.strip()
        if not question:
            self._set_status("Write a question first.", t.AMBER)
            self.query_one("#question", Input).focus()
            return
        if not self.configs:
            self._set_status("Add at least one configuration before running.", t.AMBER)
            return
        if not settings.api_key():
            self._set_status("Cannot run: add your OpenRouter API key in the Settings tab.", t.RED)
            return
        self.query_one("#results", VerticalScroll).remove_children()
        self._set_status(f"Running {len(self.configs)} configuration(s)…", t.AMBER)
        self._set_chat_running(True)
        self.run_configs(question, self.configs)

    def _set_chat_running(self, running: bool) -> None:
        self.running = running
        self._refresh_chat_buttons()

    @work(thread=True, exclusive=True)
    def run_configs(self, question: str, configs: tuple[PipelineConfig, ...]) -> None:
        """Run each configuration off the UI thread, in the order they were added."""
        try:
            shown = []
            for index, config in enumerate(configs, start=1):
                self.call_from_thread(self._set_status, f"Running {config.label} ({index}/{len(configs)})…", t.AMBER)
                result = answer_question(question, config.sql_model_id, answer_model_id=config.answer_model_id)
                shown.append((self.call_from_thread(self._append_result, config.label, result), config.label, result))
            if PROVIDER_STATS and any(call.get("generation_id") for _, _, result in shown for call in result["llm_calls"]):
                # OpenRouter publishes its stats seconds after a call: fetch them now, outside every timer.
                self.call_from_thread(self._set_status, "Answers ready · fetching provider timings from OpenRouter…", t.AMBER)
                attach_provider_stats([call for _, _, result in shown for call in result["llm_calls"]])
                for card, label, result in shown:
                    self.call_from_thread(card.update, self._result_renderable(label, result))
            self.call_from_thread(self._set_status, f"Finished {len(configs)} configuration(s)")
        except Exception as error:
            self.call_from_thread(self._set_status, f"Run failed: {error}", t.RED)
        finally:
            self.call_from_thread(self._set_chat_running, False)

    def _append_result(self, label: str, result: dict) -> Static:
        card = Static(self._result_renderable(label, result), classes="result-card")
        self.query_one("#results", VerticalScroll).mount(card)
        return card

    @staticmethod
    def _usage_strip(result: dict) -> Table:
        """This answer's own input / output / total tokens, cost and latency, summed over its LLM calls."""
        calls = result.get("llm_calls") or []
        reported = [call for call in calls if call.get("prompt_tokens") is not None or call.get("completion_tokens") is not None]
        tokens_in = sum(call.get("prompt_tokens") or 0 for call in reported)
        tokens_out = sum(call.get("completion_tokens") or 0 for call in reported)
        cost = result.get("total_cost_usd")
        if cost is None:
            cost_text, cost_note = "n/a", "not reported"
        else:
            billed = billed_by_openrouter(result)
            cost_text, cost_note = f"{'' if billed else '≈'}${cost:.6f}", "billed" if billed else "estimated"
        cells = (("Input tokens", f"{tokens_in:,}" if reported else "n/a", "sent to the LLM"),
                 ("Output tokens", f"{tokens_out:,}" if reported else "n/a", "generated"),
                 ("Total tokens", f"{tokens_in + tokens_out:,}" if reported else "n/a", "input + output"),
                 ("Cost", cost_text, cost_note),
                 ("Latency", f"{result['total_latency_s']:.2f}s", "question → answer"),
                 ("Attempts", str(result["attempts"]), "incl. retries"))
        strip = Table(box=None, show_header=False, pad_edge=False, padding=(0, 4, 0, 0))
        for _ in cells:
            strip.add_column(no_wrap=True)
        strip.add_row(*(Text(name.upper(), style=f"bold {t.DIM}") for name, _, _ in cells))
        strip.add_row(*(Text(value, style=f"bold {t.TEXT}") for _, value, _ in cells))
        strip.add_row(*(Text(note, style=t.DIM) for _, _, note in cells))
        return strip

    @staticmethod
    def _timing_table(result: dict) -> Group:
        """Where this answer's time went: each LLM call (with OpenRouter's own timings and the provider
        that served it), the database query and local work. The rows add up to the total."""
        def secs(value: float | None, digits: int = 2) -> Text:
            return Text("n/a" if value is None else f"{value:.{digits}f}s", style=t.DIM if value is None else t.TEXT)

        table = Table(box=None, header_style=f"bold {t.BLUE}", pad_edge=False, padding=(0, 3, 0, 0))
        for name, justify in (("Stage", "left"), ("Our timer", "right"), ("Tries", "right"), ("Provider", "left"),
                              ("At OpenRouter", "right"), ("First token", "right"), ("Outside OR", "right")):
            table.add_column(name, justify=justify, no_wrap=True)
        notes = []
        for call in result.get("llm_calls") or []:
            if call.get("step") == "sql_generation":
                stage = "SQL generation" + (f" #{call['attempt']}" if call.get("attempt", 1) > 1 else "")
            else:
                stage = "Answer"
            stats = call.get("provider_stats") or {}
            final = call.get("final_attempt_latency_s")
            outside = None if final is None or stats.get("generation_time_s") is None else final - stats["generation_time_s"]
            tries = call.get("transport_attempts") or 1
            stage_text = Text(f"{stage} ✗" if call.get("error") else stage,
                              style=f"bold {t.RED if call.get('error') else t.TEXT}")
            if call.get("error"):
                notes.append(f"{stage} failed after {tries} attempt(s): {call['error']}")
            elif tries > 1 and call.get("latency_s") is not None and final is not None:
                errors = "; ".join(call.get("transport_errors") or [])
                notes.append(f"{stage}: {tries - 1} failed attempt(s) + backoff took {call['latency_s'] - final:.2f}s "
                             f"({errors[:160]})")
            if stats.get("error"):
                notes.append(f"{stage}: OpenRouter stats unavailable ({stats['error']})")
            elif call.get("generation_id") and not stats and not call.get("error"):
                notes.append(f"{stage}: fetching OpenRouter's timings…")
            provider = call.get("provider_name") or stats.get("provider_name") or "n/a"
            tried = [str(entry.get("provider_name")) for entry in stats.get("provider_attempts") or []]
            if len(tried) > 1:
                provider += f"  (tried {' → '.join(tried)})"
            table.add_row(stage_text, secs(call.get("latency_s")), Text(str(tries), style=t.AMBER if tries > 1 else t.DIM),
                          Text(provider, style=t.DIM if provider == "n/a" else t.TEAL), secs(stats.get("generation_time_s")),
                          secs(stats.get("first_token_s")), secs(outside))
        blank = Text("")
        table.add_row(Text("Query execution", style=f"bold {t.TEXT}"), secs(result.get("execution_latency_s"), 3),
                      blank, Text("SQLite, local", style=t.DIM), blank, blank, blank)
        table.add_row(Text("Local work", style=f"bold {t.TEXT}"), secs(result.get("other_latency_s"), 3),
                      blank, Text("schema, validation, checks", style=t.DIM), blank, blank, blank)
        table.add_row(Text("Total", style=f"bold {t.VIOLET}"),
                      Text(f"{result['total_latency_s']:.2f}s", style=f"bold {t.VIOLET}"), blank, blank, blank, blank, blank)
        legend = Text("Our timer: measured on this machine, failed attempts and backoff included. At OpenRouter and "
                      "First token: reported by OpenRouter for the request that succeeded (routing + provider; queue + "
                      "prompt processing). Outside OR: our timer for that request minus At OpenRouter (network, TLS, "
                      "client).", style=t.DIM)
        return Group(table, *(Text(note, style=t.AMBER) for note in notes), legend)

    @staticmethod
    def _rows_section(result: dict) -> list:
        """The returned rows (first ROWS_SHOWN), with a note when more were returned."""
        table = Table(show_header=True, header_style=f"bold {t.BLUE}", box=None, pad_edge=False,
                      row_styles=["", f"on {t.SURFACE_2}"])
        for column in result["columns"]:
            table.add_column(str(column), overflow="fold")
        for row in result["rows"][:ROWS_SHOWN]:
            table.add_row(*(str(value) if value is not None else "NULL" for value in row))
        more = len(result["rows"]) - ROWS_SHOWN
        return [Text(f"\nROWS  ·  {len(result['rows'])}", style=f"bold {t.BLUE}"),
                table if result["columns"] else Text("No rows returned.", style=t.MUTED),
                *([Text(f"… {more} more rows not shown", style=t.DIM)] if more > 0 else [])]

    @classmethod
    def _analysis(cls, result: dict) -> list:
        """Everything behind the answer: usage, timing, the generated SQL and the rows it returned."""
        sections = [Text(""), Rule(Text(" ANALYSIS ", style=f"bold {t.VIOLET}"), style=t.BORDER, align="left"),
                    Text(""), cls._usage_strip(result), Text("\nTIMING", style=f"bold {t.AMBER}"), cls._timing_table(result)]
        if result.get("sql"):
            sections += [Text("\nGENERATED SQL", style=f"bold {t.VIOLET}"),
                         Syntax(result["sql"], "sql", theme="dracula", word_wrap=True, background_color=t.BG)]
        if result["columns"] or result["rows"]:
            sections += cls._rows_section(result)
        return sections

    @classmethod
    def _result_renderable(cls, label: str, result: dict) -> Group:
        """The answer first; the analysis (usage, timing, SQL, rows) below it."""
        slugs = (f"SQL {result['sql_model']}" if result["sql_model"] == result["answer_model"]
                 else f"SQL {result['sql_model']}  ·  answer {result['answer_model']}")
        title = Text.assemble((f" {label} ", f"bold {t.BG} on {t.VIOLET}"), (f"  {slugs} ", t.MUTED))
        if result["status"] == "ok":
            headline = [Text("ANSWER", style=f"bold {t.TEAL}"),
                        Text(result["answer"] or "(No answer returned)", style=f"bold {t.TEXT}")]
            border = t.BORDER
        else:
            headline = [Text.assemble(("✗ Failed", f"bold {t.RED}"), (f" during {result.get('error_stage')}", t.MUTED)),
                        Text(str(result.get("error")), style=t.TEXT)]
            border = t.RED
        body = Group(*headline, *cls._analysis(result))
        return Group(Panel(body, title=title, title_align="left", border_style=border, padding=(1, 2)))
