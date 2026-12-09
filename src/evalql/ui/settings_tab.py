"""Settings tab: the OpenRouter API key, the model registry, and the generation settings
(temperature, SQL retries, transport retries).

Changes are saved at once (``data/settings.json``; the key to ``.env``) and apply to the next
question or eval run. They are locked while a question or an eval is running, so one run never
mixes two sets of settings.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Button, DataTable, Input, Label, Static

from evalql import settings
from evalql.config import DEFAULT_MODEL_REGISTRY
from evalql.infrastructure.llm import reset_client
from evalql.settings import RETRIES_RANGE, TEMPERATURE_RANGE, Settings, SettingsError
from evalql.ui import theme as t
from evalql.ui.dialogs import ConfirmDialog

BUSY_MESSAGE = "Wait for the running question or eval to finish before changing settings."


class SettingsPane(VerticalScroll):
    """API key, model registry and generation settings."""

    class Changed(Message):
        """Saved settings or the API key changed."""

    DEFAULT_CSS = f"""
    SettingsPane {{ height: 1fr; padding-right: 1; scrollbar-size-vertical: 1; }}
    SettingsPane > .panel {{ margin-bottom: 1; }}
    SettingsPane .caption {{ height: auto; margin-bottom: 1; }}
    .settings-row {{ height: auto; margin-bottom: 1; }}
    .settings-row .field {{ width: auto; height: auto; margin-right: 2; }}
    .settings-row .field-label {{ color: {t.DIM}; text-style: bold; padding-left: 1; }}
    .settings-row Button {{ margin-left: 0; margin-right: 1; }}
    #api-key {{ width: 64; }}
    #model-label {{ width: 30; }}
    #model-slug {{ width: 52; }}
    #gen-temperature, #gen-retries, #gen-transport {{ width: 16; }}
    #model-table {{ height: auto; max-height: 16; background: {t.SURFACE}; margin-bottom: 1; }}
    #settings-status {{ height: auto; margin: 0 0 1 1; }}
    """

    def __init__(self, is_busy: Callable[[], bool]) -> None:
        """``is_busy`` tells whether a question or an eval is running (settings are locked meanwhile)."""
        super().__init__()
        self.is_busy = is_busy

    def compose(self) -> ComposeResult:
        yield Static(id="settings-status")

        key_panel = Vertical(classes="panel")
        key_panel.border_title = "OpenRouter API key"
        key_panel.styles.padding = (1, 2)
        with key_panel:
            yield Static(id="api-key-state", classes="caption")
            with Horizontal(classes="settings-row"):
                with self._field("NEW KEY"):
                    yield Input(placeholder="sk-or-…", password=True, id="api-key")
                with self._field(" "):
                    yield Button("Save key", id="api-key-save", variant="primary")
                with self._field(" "):
                    yield Button("Remove key", id="api-key-remove")

        models = Vertical(classes="panel")
        models.border_title = "Model registry"
        models.styles.padding = (1, 2)
        with models:
            yield Static(Text("The models offered in Chat and Evals. The name is what you see; the slug is the "
                              "OpenRouter model id (find them at https://openrouter.ai/models). Highlight a row to "
                              "edit it; adding a name that exists updates its slug.", style=t.MUTED), classes="caption")
            table = DataTable(id="model-table", cursor_type="row", zebra_stripes=True)
            table.cursor_foreground_priority = "renderable"
            yield table
            with Horizontal(classes="settings-row"):
                with self._field("NAME"):
                    yield Input(placeholder="e.g. GPT-4o mini", id="model-label")
                with self._field("OPENROUTER SLUG"):
                    yield Input(placeholder="e.g. openai/gpt-4o-mini", id="model-slug")
                with self._field(" "):
                    yield Button("+ Add / update", id="model-add", variant="primary")
            with Horizontal(classes="settings-row"):
                yield Button("Remove selected", id="model-remove")
                yield Button("Restore default models", id="model-defaults")

        generation = Vertical(classes="panel")
        generation.border_title = "Generation"
        generation.styles.padding = (1, 2)
        with generation:
            yield Static(Text("Applied to every model, so comparisons stay fair. Each eval run records the values it "
                              "used; a run can only be resumed with the same values.", style=t.MUTED), classes="caption")
            with Horizontal(classes="settings-row"):
                with self._field("TEMPERATURE"):
                    yield Input(type="number", id="gen-temperature")
                with self._field("SQL RETRIES"):
                    yield Input(type="integer", id="gen-retries")
                with self._field("TRANSPORT RETRIES"):
                    yield Input(type="integer", id="gen-transport")
                with self._field(" "):
                    yield Button("Save", id="gen-save", variant="primary")
                with self._field(" "):
                    yield Button("Reset to defaults", id="gen-defaults")

    @staticmethod
    def _field(label: str) -> Vertical:
        field = Vertical(classes="field")
        field.compose_add_child(Label(label, classes="field-label"))
        return field

    def on_mount(self) -> None:
        low, high = TEMPERATURE_RANGE
        retries = f"{RETRIES_RANGE[0]}–{RETRIES_RANGE[1]}"
        tips = {"#gen-temperature": f"Sampling temperature, {low:g}–{high:g}. 0 gives the most repeatable SQL.",
                "#gen-retries": f"Extra SQL attempts after the SQL fails validation or execution ({retries}).",
                "#gen-transport": f"Extra attempts after a rate limit, server error or network error ({retries}).",
                "#api-key": "Saved to .env in the app folder and used from the next request."}
        for selector, tip in tips.items():
            self.query_one(selector).tooltip = tip
        self.query_one("#model-table", DataTable).add_columns("Name", "OpenRouter slug")
        self._show(settings.current())
        self._show_key_state()

    # --- display ----------------------------------------------------------------------------------------
    def _show(self, current: Settings) -> None:
        table = self.query_one("#model-table", DataTable)
        table.clear()
        for label, slug in current.models.items():
            table.add_row(Text(label, style=f"bold {t.TEXT}"), Text(slug, style=t.TEAL), key=label)
        self.query_one("#gen-temperature", Input).value = f"{current.temperature:g}"
        self.query_one("#gen-retries", Input).value = str(current.max_retries)
        self.query_one("#gen-transport", Input).value = str(current.transport_retries)

    def _show_key_state(self) -> None:
        key = settings.api_key()
        state = Text("Current key: ", style=t.MUTED)
        state.append(settings.masked_api_key(), style=f"bold {t.GREEN if key else t.AMBER}")
        state.append("   Get one at https://openrouter.ai/keys. Saved to .env in the app folder; used from the next "
                     "request.", style=t.MUTED)
        self.query_one("#api-key-state", Static).update(state)

    def _status(self, message: str, colour: str = t.TEAL) -> None:
        self.query_one("#settings-status", Static).update(Text(f"● {message}", style=colour))

    # --- saving -----------------------------------------------------------------------------------------
    def _apply(self, new: Settings, message: str) -> bool:
        """Save new settings unless something is running or they are invalid; True when saved."""
        if self.is_busy():
            self._status(BUSY_MESSAGE, t.AMBER)
            return False
        try:
            settings.save(new)
        except SettingsError as error:
            self._status(str(error), t.RED)
            return False
        except OSError as error:
            self._status(f"Could not save the settings: {error}", t.RED)
            return False
        self._show(new)
        self._status(message)
        self.post_message(self.Changed())
        return True

    # --- API key ----------------------------------------------------------------------------------------
    @on(Button.Pressed, "#api-key-save")
    @on(Input.Submitted, "#api-key")
    def save_key(self) -> None:
        box = self.query_one("#api-key", Input)
        if not box.value.strip():
            self._status("Paste a key first.", t.AMBER)
            return
        self._store_key(box.value, "API key saved.")

    @on(Button.Pressed, "#api-key-remove")
    def remove_key(self) -> None:
        if settings.api_key():
            self.app.push_screen(ConfirmDialog("Remove API key", "Remove the OpenRouter key from .env? Chat and Evals "
                                               "cannot run until a key is added again.", "Remove"),
                                 lambda confirmed: self._store_key("", "API key removed.") if confirmed else None)

    def _store_key(self, key: str, message: str) -> None:
        if self.is_busy():
            self._status(BUSY_MESSAGE, t.AMBER)
            return
        try:
            settings.save_api_key(key)
        except SettingsError as error:
            self._status(str(error), t.RED)
            return
        except OSError as error:
            self._status(f"Could not write .env: {error}", t.RED)
            return
        reset_client()
        self.query_one("#api-key", Input).value = ""
        self._show_key_state()
        self._status(message)
        self.post_message(self.Changed())

    # --- model registry -------------------------------------------------------------------------------
    @on(DataTable.RowHighlighted, "#model-table")
    def _model_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.has_focus and (label := event.row_key.value) in settings.current().models:
            self.query_one("#model-label", Input).value = label
            self.query_one("#model-slug", Input).value = settings.current().models[label]

    @on(Button.Pressed, "#model-add")
    @on(Input.Submitted, "#model-slug")
    def add_model(self) -> None:
        label = self.query_one("#model-label", Input).value.strip()
        slug = self.query_one("#model-slug", Input).value.strip()
        try:
            settings.check_model(label, slug)
        except SettingsError as error:
            self._status(str(error), t.RED)
            return
        current = settings.current()
        if current.models.get(label) == slug:
            self._status(f"{label} is already registered as {slug}.", t.AMBER)
            return
        verb = "Updated" if label in current.models else "Added"
        if self._apply(replace(current, models={**current.models, label: slug}), f"{verb} {label} → {slug}."):
            self.query_one("#model-label", Input).value = ""
            self.query_one("#model-slug", Input).value = ""

    @on(Button.Pressed, "#model-remove")
    def remove_model(self) -> None:
        table = self.query_one("#model-table", DataTable)
        current = settings.current()
        if not table.row_count:
            return
        label = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
        if len(current.models) == 1:
            self._status("Keep at least one model in the registry.", t.AMBER)
            return
        models = {name: slug for name, slug in current.models.items() if name != label}
        self._apply(replace(current, models=models),
                    f"Removed {label}. Configurations that used it were dropped from Chat and Evals.")

    @on(Button.Pressed, "#model-defaults")
    def restore_models(self) -> None:
        self.app.push_screen(
            ConfirmDialog("Restore default models", "Replace the registry with the default models? Models you added "
                          "are removed.", "Restore"),
            lambda confirmed: self._apply(replace(settings.current(), models=dict(DEFAULT_MODEL_REGISTRY)),
                                          "Default models restored.") if confirmed else None)

    # --- generation -------------------------------------------------------------------------------------
    @on(Button.Pressed, "#gen-save")
    def save_generation(self) -> None:
        try:
            temperature = float(self.query_one("#gen-temperature", Input).value)
            retries = int(self.query_one("#gen-retries", Input).value)
            transport = int(self.query_one("#gen-transport", Input).value)
        except ValueError:
            self._status("Temperature takes a number; both retry boxes take whole numbers.", t.RED)
            return
        self._apply(replace(settings.current(), temperature=temperature, max_retries=retries,
                            transport_retries=transport), "Generation settings saved.")

    @on(Button.Pressed, "#gen-defaults")
    def reset_generation(self) -> None:
        defaults = Settings()
        self._apply(replace(settings.current(), temperature=defaults.temperature, max_retries=defaults.max_retries,
                            transport_retries=defaults.transport_retries), "Generation settings reset to the defaults.")
