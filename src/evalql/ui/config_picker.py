"""Modal for building the explicit list of configurations (SQL model → answer model) to compare.

Shared by the Chat and Evals tabs.
"""
from __future__ import annotations

from collections.abc import Sequence

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label, OptionList, Select
from textual.widgets.option_list import Option

from evalql.core.pipeline_config import PipelineConfig
from evalql.settings import model_registry
from evalql.ui import theme as t


class ConfigPicker(ModalScreen[tuple[PipelineConfig, ...] | None]):
    """Add pairs one by one; dismisses with the list, or None when cancelled."""

    def __init__(self, configs: Sequence[PipelineConfig]) -> None:
        super().__init__()
        self.configs = list(configs)

    def compose(self) -> ComposeResult:
        registry = model_registry()
        models = [(label, label) for label in registry]
        first = next(iter(registry))
        with Container(id="config-dialog"):
            yield Label("Configurations to compare", classes="dialog-title")
            yield Label("Each configuration is a pair: the model that writes the SQL and the model that writes "
                        "the answer from its rows. Pick the same model twice to use one model for both.", classes="muted")
            with Horizontal(id="pair-row"):
                with Vertical(classes="field"):
                    yield Label("SQL MODEL", classes="field-label")
                    yield Select(models, value=first, allow_blank=False, id="pair-sql")
                with Vertical(classes="field"):
                    yield Label("ANSWER MODEL", classes="field-label")
                    yield Select(models, value=first, allow_blank=False, id="pair-answer")
                yield Button("+ Add", id="pair-add", variant="primary")
            yield OptionList(id="pair-list")
            yield Label("", id="pair-hint", classes="muted")
            with Horizontal(classes="dialog-actions"):
                yield Button("Remove selected", id="pair-remove")
                yield Button("Cancel", id="cancel")
                yield Button("Apply", id="apply", variant="primary")

    def on_mount(self) -> None:
        self._refresh()

    def _refresh(self, hint: str = "") -> None:
        pairs = self.query_one("#pair-list", OptionList)
        pairs.clear_options()
        pairs.add_options([Option(f"{index}.  SQL {config.sql_model}   →   answer {config.answer_model}", id=str(index))
                           for index, config in enumerate(self.configs, start=1)])
        self.query_one("#pair-hint", Label).update(hint or f"{len(self.configs)} configuration(s).")
        apply = self.query_one("#apply", Button)
        apply.disabled = not self.configs
        apply.tooltip = "Add at least one configuration first." if apply.disabled else "Use these configurations."
        self.query_one("#pair-remove", Button).disabled = not self.configs

    @on(Button.Pressed, "#pair-add")
    def add_pair(self) -> None:
        config = PipelineConfig(self.query_one("#pair-sql", Select).value, self.query_one("#pair-answer", Select).value)
        if config in self.configs:
            self._refresh(f"{config.label} is already in the list.")
            return
        self.configs.append(config)
        self._refresh()

    @on(Button.Pressed, "#pair-remove")
    def remove_pair(self) -> None:
        highlighted = self.query_one("#pair-list", OptionList).highlighted
        if highlighted is None:
            self._refresh("Highlight a configuration in the list first.")
            return
        removed = self.configs.pop(highlighted)
        self._refresh(f"Removed {removed.label}.")

    @on(Button.Pressed, "#cancel")
    def cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#apply")
    def apply(self) -> None:
        if self.configs:
            self.dismiss(tuple(self.configs))


def configs_summary(prefix: str, configs: Sequence[PipelineConfig]) -> Text:
    """One line naming the chosen configurations, for the Chat and Evals headers."""
    summary = Text(f"{prefix}  ", style=t.DIM)
    if not configs:
        return summary.append("no configurations chosen", style=t.AMBER)
    for index, config in enumerate(configs):
        if index:
            summary.append("  ·  ", style=t.DIM)
        summary.append(config.label, style=f"bold {t.TEXT}")
    return summary
