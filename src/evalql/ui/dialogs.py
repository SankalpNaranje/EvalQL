"""Small modal dialogs used by the Evals, Datasets and Settings tabs."""
from collections.abc import Iterable
from pathlib import Path

from textual import on
from textual.app import ComposeResult
from textual.containers import Container, Horizontal
from textual.screen import ModalScreen
from textual.widgets import Button, DirectoryTree, Input, Label, OptionList
from textual.widgets.option_list import Option


class ConfirmDialog(ModalScreen[bool]):
    """Yes/no question; dismisses with True only when the user confirms."""

    def __init__(self, title: str, message: str, confirm_label: str = "Continue") -> None:
        super().__init__()
        self.title_text, self.message, self.confirm_label = title, message, confirm_label

    def compose(self) -> ComposeResult:
        with Container(id="model-dialog"):
            yield Label(self.title_text, classes="dialog-title")
            yield Label(self.message, classes="muted")
            with Horizontal(classes="dialog-actions"):
                yield Button("Cancel", id="cancel")
                yield Button(self.confirm_label, id="confirm", variant="warning")

    @on(Button.Pressed, "#cancel")
    def cancel(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#confirm")
    def confirm(self) -> None:
        self.dismiss(True)


class RunPicker(ModalScreen[str | None]):
    """Pick a previous eval run; dismisses with its run_id or None."""

    def __init__(self, runs: list[dict]) -> None:
        super().__init__()
        self.runs = runs

    def compose(self) -> ComposeResult:
        with Container(id="model-dialog"):
            yield Label("Load a previous run", classes="dialog-title")
            if self.runs:
                yield Label("Enter opens the highlighted run.", classes="muted")
                yield OptionList(*(Option(f"{run['run_id']}  ·  {run['dataset']}  ·  {', '.join(run['configs'])}"
                                          + ("" if run["has_summary"] else "  ·  incomplete"), id=run["run_id"])
                                   for run in self.runs), id="run-options")
            else:
                yield Label("No runs yet in data/evals/runs.", classes="muted")
            with Horizontal(classes="dialog-actions"):
                yield Button("Cancel", id="cancel")

    @on(OptionList.OptionSelected, "#run-options")
    def chosen(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    @on(Button.Pressed, "#cancel")
    def cancel(self) -> None:
        self.dismiss(None)


class _DataFileTree(DirectoryTree):
    """A directory tree that lists folders and files with the given suffixes, hiding dotfiles."""

    def __init__(self, path: Path, suffixes: tuple[str, ...], **kwargs) -> None:
        self.suffixes = suffixes
        super().__init__(path, **kwargs)

    def filter_paths(self, paths: Iterable[Path]) -> Iterable[Path]:
        def shown(path: Path) -> bool:
            try:
                return not path.name.startswith(".") and (path.is_dir() or path.suffix.lower() in self.suffixes)
            except OSError:   # unreadable entries (permissions, broken links) are skipped
                return False
        return [path for path in paths if shown(path)]


class FilePicker(ModalScreen[Path | None]):
    """Browse for a file; dismisses with its path, or None when cancelled."""

    def __init__(self, title: str, start: Path, suffixes: tuple[str, ...]) -> None:
        super().__init__()
        self.title_text, self.suffixes = title, suffixes
        self.start = start if start.is_dir() else Path.home()

    def compose(self) -> ComposeResult:
        with Container(id="file-dialog"):
            yield Label(self.title_text, classes="dialog-title")
            with Horizontal(id="file-root-row"):
                yield Input(value=str(self.start), id="file-root")
                yield Button("↑ Up", id="file-up")
            yield _DataFileTree(self.start, self.suffixes, id="file-tree")
            yield Label(f"Showing folders and {' / '.join(self.suffixes)} files. Type a folder above and press "
                        "Enter to jump there; Enter or a click on a file chooses it.", id="file-hint", classes="muted")
            with Horizontal(classes="dialog-actions"):
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self.query_one("#file-tree", DirectoryTree).focus()

    def _open(self, folder: Path) -> None:
        folder = folder.expanduser()
        if not folder.is_dir():
            self.query_one("#file-hint", Label).update(f"No folder at {folder}.")
            return
        self.query_one("#file-tree", DirectoryTree).path = folder
        self.query_one("#file-root", Input).value = str(folder)

    @on(Input.Submitted, "#file-root")
    def go_to(self, event: Input.Submitted) -> None:
        self._open(Path(event.value.strip() or Path.home()))

    @on(Button.Pressed, "#file-up")
    def go_up(self) -> None:
        self._open(Path(self.query_one("#file-tree", DirectoryTree).path).resolve().parent)

    @on(DirectoryTree.FileSelected, "#file-tree")
    def chosen(self, event: DirectoryTree.FileSelected) -> None:
        self.dismiss(event.path)

    @on(Button.Pressed, "#cancel")
    def cancel(self) -> None:
        self.dismiss(None)
