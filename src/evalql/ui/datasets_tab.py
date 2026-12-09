"""Datasets tab: the expected JSON format, uploading a golden and/or security file as one dataset
pair, and the list of saved pairs.

Every chosen file is checked against the schema before anything is saved; if any file fails,
nothing is uploaded. Saved pairs appear in the Evals tab's DATASETS dropdown.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from rich.console import Group, RenderableType
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Button, DataTable, Input, Label, Static, TabbedContent, TabPane

from evalql.evals.datasets.loader import DatasetError
from evalql.evals.datasets.store import DatasetPair, check_name, delete_dataset, list_datasets, save_dataset
from evalql.evals.datasets.upload import (ACCEPTED_SUFFIXES, EXAMPLES, KINDS, RULES, TITLES, DatasetKind, FileCheck,
                                       check_file, schema_fields)
from evalql.ui import theme as t
from evalql.ui.dialogs import ConfirmDialog, FilePicker


# --- renderables ---------------------------------------------------------------------------------
def schema_view(kind: DatasetKind) -> Group:
    """The columns, rules and an example file for one dataset kind."""
    table = Table(header_style=f"bold {t.BLUE}", box=None, pad_edge=False, padding=(0, 3, 0, 0), expand=True)
    table.add_column("Column", no_wrap=True)
    table.add_column("Type", no_wrap=True)
    table.add_column("Required", no_wrap=True)
    table.add_column("Allowed values / default", ratio=2)
    table.add_column("Meaning", ratio=3)
    for spec in schema_fields(kind):
        allowed = ", ".join(spec.allowed) if spec.allowed else ""
        if not spec.required:
            allowed = f"{allowed}  (default {spec.default})" if allowed else f"default {spec.default}"
        table.add_row(Text(spec.name, style=f"bold {t.TEXT}"), Text(spec.type_text, style=t.TEAL),
                      Text("required", style=t.AMBER) if spec.required else Text("optional", style=t.DIM),
                      Text(allowed, style=t.MUTED), Text(spec.description, style=t.TEXT))
    rules = Text()
    for rule in RULES[kind]:
        rules.append("  • ", style=t.VIOLET).append(rule + "\n", style=t.TEXT)
    example = json.dumps(EXAMPLES[kind], indent=2, ensure_ascii=False)
    return Group(
        Text.assemble(("A ", t.MUTED), (".json", f"bold {t.TEXT}"), (" file holding a JSON array of records (a ", t.MUTED),
                      (".jsonl", f"bold {t.TEXT}"), (" file with one record per line also works). Column names must "
                       "match exactly: missing required columns and unknown columns are rejected.\n", t.MUTED)),
        table, Text("\nRULES", style=f"bold {t.AMBER}"), rules,
        Text("EXAMPLE FILE", style=f"bold {t.VIOLET}"),
        Syntax(example, "json", theme="dracula", word_wrap=True, background_color=t.BG))


def check_report(checks: list[FileCheck], saving: bool, saved: DatasetPair | None, error: str | None) -> Group:
    """What each file's checks found, and whether the pair was saved."""
    parts: list[RenderableType] = []
    for check in checks:
        title = TITLES[check.kind]
        if check.ok:
            parts.append(Text.assemble((f"✓ {title} passed", f"bold {t.GREEN}"),
                                       (f"  ·  {len(check.records)} records  ·  {check.path.name}", t.MUTED)))
        else:
            counted = f"  ·  {check.total} records" if check.total else ""
            parts.append(Text.assemble((f"✗ {title} failed", f"bold {t.RED}"), (f"{counted}  ·  {check.path}", t.MUTED)))
        parts += [Text(f"    {message}", style=t.RED) for message in check.errors]
        if check.warnings:
            parts.append(Text(f"    {len(check.warnings)} warning(s), not blocking:", style=t.AMBER))
            parts += [Text(f"    {message}", style=t.AMBER) for message in check.warnings]
        parts.append(Text(""))
    if saved is not None:
        parts.append(Text(f"Saved as {saved.name!r} ({saved.contents}). Choose it under DATASETS in the Evals tab.",
                          style=f"bold {t.GREEN}"))
    elif error:
        parts.append(Text(f"Not uploaded: {error}", style=f"bold {t.RED}"))
    elif all(check.ok for check in checks):
        parts.append(Text("Every file passes. Press ⤒ Upload to save them as a dataset.", style=t.TEAL))
    else:
        verb = "Not uploaded" if saving else "Fix these errors before uploading"
        parts.append(Text(f"{verb}: every chosen file must pass its checks.", style=f"bold {t.RED}"))
    return Group(*parts)


def _uploaded_at(pair: DatasetPair) -> str:
    if pair.builtin or not pair.created_at:
        return "shipped with the app"
    return datetime.fromisoformat(pair.created_at).astimezone().strftime("%Y-%m-%d %H:%M")


# --- pane -------------------------------------------------------------------------------------------
class DatasetsPane(VerticalScroll):
    """Upload controls, saved dataset pairs, and the documented JSON format."""

    class Changed(Message):
        """A dataset pair was uploaded or deleted."""

    DEFAULT_CSS = f"""
    DatasetsPane {{ height: 1fr; padding-right: 1; scrollbar-size-vertical: 1; }}
    DatasetsPane > .panel {{ margin-bottom: 1; }}
    DatasetsPane .caption {{ height: auto; margin-bottom: 1; }}
    .upload-row {{ height: auto; margin-bottom: 1; }}
    .upload-row .field {{ width: auto; height: auto; margin-right: 2; }}
    .upload-row .field-label {{ color: {t.DIM}; text-style: bold; padding-left: 1; }}
    .upload-row Button {{ margin-left: 0; margin-right: 1; }}
    .upload-row .field Button {{ margin-top: 0; }}
    #upload-name {{ width: 40; }}
    .file-input {{ width: 72; }}
    #upload-report {{ height: auto; padding: 1 2; border: round {t.BORDER}; background: {t.BG}; }}
    #dataset-table {{ height: auto; max-height: 14; background: {t.SURFACE}; margin-bottom: 1; }}
    #schema-tabs {{ height: auto; }}
    #schema-tabs > ContentSwitcher {{ height: auto; }}
    #schema-tabs TabPane {{ height: auto; padding: 1 1 0 1; }}
    """

    def __init__(self) -> None:
        super().__init__()
        self.busy = False
        self.pairs: dict[str, DatasetPair] = {}

    def compose(self) -> ComposeResult:
        upload = Vertical(id="upload-panel", classes="panel")
        upload.border_title = "Upload a dataset"
        upload.styles.padding = (1, 2)
        with upload:
            yield Static(Text("Upload a golden file, a security file, or both: they are saved together as one dataset "
                              "you can pick in the Evals tab. Every file is checked against the expected format shown "
                              "below; if any chosen file fails, nothing is uploaded.", style=t.MUTED), classes="caption")
            with Horizontal(classes="upload-row"):
                with self._field("DATASET NAME"):
                    yield Input(placeholder="e.g. Finance questions v2", id="upload-name")
            for kind in KINDS:
                with Horizontal(classes="upload-row"):
                    with self._field(f"{TITLES[kind].upper()} FILE (optional)"):
                        yield Input(placeholder="path to a .json file, or ⌕ Browse", id=f"upload-{kind}",
                                    classes="file-input")
                    with self._field(" "):
                        yield Button("⌕ Browse", id=f"browse-{kind}")
            with Horizontal(classes="upload-row"):
                yield Button("✓ Check files", id="upload-check")
                yield Button("⤒ Upload", id="upload-save", variant="primary")
                yield Button("✕ Clear", id="upload-clear")
            yield Static(Text("Choose a file to check it.", style=t.DIM), id="upload-report")

        saved = Vertical(id="saved-panel", classes="panel")
        saved.border_title = "Saved datasets"
        saved.styles.padding = (1, 2)
        with saved:
            table = DataTable(id="dataset-table", cursor_type="row", zebra_stripes=True)
            table.cursor_foreground_priority = "renderable"
            yield table
            with Horizontal(classes="upload-row"):
                yield Button("🗑 Delete selected", id="dataset-delete")

        schema = Vertical(id="schema-panel", classes="panel")
        schema.border_title = "Expected JSON format"
        schema.styles.padding = (1, 2)
        with schema:
            with TabbedContent(id="schema-tabs"):
                for kind in KINDS:
                    with TabPane(f"{TITLES[kind]} schema", id=f"schema-{kind}"):
                        yield Static(schema_view(kind))

    @staticmethod
    def _field(label: str) -> Vertical:
        field = Vertical(classes="field")
        field.compose_add_child(Label(label, classes="field-label"))
        return field

    def on_mount(self) -> None:
        self.query_one("#dataset-table", DataTable).add_columns("Name", "Contents", "Uploaded", "Source files", "ID")
        self.refresh_list()

    # --- saved datasets ---------------------------------------------------------------------------
    def refresh_list(self) -> None:
        table = self.query_one("#dataset-table", DataTable)
        table.clear()
        self.pairs = {pair.id: pair for pair in list_datasets()}
        for pair in self.pairs.values():
            sources = ", ".join(pair.sources.values())
            table.add_row(Text(pair.name, style=f"bold {t.TEXT}"), pair.contents, _uploaded_at(pair),
                          Text(sources, style=t.MUTED), Text(pair.id, style=t.DIM), key=pair.id)
        self._refresh_buttons()

    def _selected_pair(self) -> DatasetPair | None:
        table = self.query_one("#dataset-table", DataTable)
        if not table.row_count:
            return None
        key = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
        return self.pairs.get(key)

    @on(DataTable.RowHighlighted, "#dataset-table")
    def _row_highlighted(self) -> None:
        self._refresh_buttons()

    @on(Button.Pressed, "#dataset-delete")
    def delete_selected(self) -> None:
        pair = self._selected_pair()
        if pair is None or pair.builtin or self.busy:
            return
        message = (f"Delete {pair.name!r} ({pair.contents})? Its files are removed from this computer. "
                   "Earlier eval runs keep their results.")
        self.app.push_screen(ConfirmDialog("Delete dataset", message, "Delete"),
                             lambda confirmed: self._delete(pair) if confirmed else None)

    def _delete(self, pair: DatasetPair) -> None:
        try:
            delete_dataset(pair.id)
        except (DatasetError, OSError) as error:
            self._report(Text(f"Could not delete {pair.name!r}: {error}", style=t.RED))
            return
        self._report(Text(f"Deleted {pair.name!r}.", style=t.TEAL))
        self.refresh_list()
        self.post_message(self.Changed())

    # --- upload -------------------------------------------------------------------------------------
    def _chosen_files(self) -> dict[DatasetKind, Path]:
        files = {}
        for kind in KINDS:
            text = self.query_one(f"#upload-{kind}", Input).value.strip().strip('"')
            if text:
                files[kind] = Path(text).expanduser()
        return files

    def _check_blocker(self) -> str | None:
        return None if self._chosen_files() else "Choose a golden file, a security file, or both."

    def _upload_blocker(self) -> str | None:
        if blocker := self._check_blocker():
            return blocker
        if not self.query_one("#upload-name", Input).value.strip():
            return "Give the dataset a name."
        return None

    def _refresh_buttons(self) -> None:
        upload_blocker, check_blocker = self._upload_blocker(), self._check_blocker()
        pair = self._selected_pair()
        delete_blocker = ("No dataset selected." if pair is None
                          else "The built-in dataset cannot be deleted." if pair.builtin else None)
        rules = {"#upload-check": (check_blocker, "Check the chosen files without saving them."),
                 "#upload-save": (upload_blocker, "Check the chosen files and save them if every one passes."),
                 "#dataset-delete": (delete_blocker, "Delete the highlighted dataset.")}
        for selector, (blocker, help_text) in rules.items():
            button = self.query_one(selector, Button)
            button.disabled = self.busy or blocker is not None
            button.tooltip = "Wait for the check to finish." if self.busy else blocker or help_text

    @on(Input.Changed, "#upload-name, #upload-golden, #upload-security")
    def _inputs_changed(self) -> None:
        self._refresh_buttons()

    @on(Button.Pressed, "#browse-golden, #browse-security")
    def browse(self, event: Button.Pressed) -> None:
        kind: DatasetKind = event.button.id.removeprefix("browse-")
        box = self.query_one(f"#upload-{kind}", Input)
        current = Path(box.value.strip().strip('"')).expanduser() if box.value.strip() else Path.home()
        start = current if current.is_dir() else current.parent

        def picked(path: Path | None) -> None:
            if path is not None:
                box.value = str(path)

        self.app.push_screen(FilePicker(f"Choose the {TITLES[kind].lower()} file", start, ACCEPTED_SUFFIXES), picked)

    @on(Button.Pressed, "#upload-clear")
    def clear_form(self) -> None:
        for selector in ("#upload-name", "#upload-golden", "#upload-security"):
            self.query_one(selector, Input).value = ""
        self._report(Text("Choose a file to check it.", style=t.DIM))

    @on(Button.Pressed, "#upload-check")
    def check_only(self) -> None:
        self._start(save=False)

    @on(Button.Pressed, "#upload-save")
    def upload(self) -> None:
        self._start(save=True)

    def _start(self, save: bool) -> None:
        if self.busy:
            return
        if blocker := self._upload_blocker() if save else self._check_blocker():
            self._report(Text(blocker, style=t.AMBER))
            return
        name = self.query_one("#upload-name", Input).value if save else None
        if name is not None:
            try:
                name = check_name(name)
            except DatasetError as error:
                self._report(Text(str(error), style=t.AMBER))
                return
        self.busy = True
        self._refresh_buttons()
        self._report(Text("Checking… golden SQL runs against the database, which can take a few seconds.", style=t.AMBER))
        self._check(self._chosen_files(), name)

    @work(thread=True, exclusive=True, group="datasets")
    def _check(self, files: dict[DatasetKind, Path], name: str | None) -> None:
        """Check every file off the UI thread; save the pair only when all of them pass."""
        checks: list[FileCheck] = []
        saved, error = None, None
        try:
            for kind, path in files.items():
                checks.append(check_file(kind, path))
            if name is not None and all(check.ok for check in checks):
                saved = save_dataset(name, checks)
        except (DatasetError, OSError) as failure:
            error = str(failure)
        except Exception as failure:   # never let a bad file close the app
            error = f"{type(failure).__name__}: {failure}"
        self.app.call_from_thread(self._checked, checks, name is not None, saved, error)

    def _checked(self, checks: list[FileCheck], saving: bool, saved: DatasetPair | None, error: str | None) -> None:
        self.busy = False
        self._report(check_report(checks, saving, saved, error))
        if saved is not None:
            for selector in ("#upload-name", "#upload-golden", "#upload-security"):
                self.query_one(selector, Input).value = ""
            self.refresh_list()
            self.post_message(self.Changed())
        self._refresh_buttons()

    def _report(self, renderable: RenderableType) -> None:
        self.query_one("#upload-report", Static).update(renderable)
