"""Shared palette, hero banner and small rich helpers for the EvalQL terminal."""
from __future__ import annotations

from rich.color import Color
from rich.text import Text

# --- "Aurora" palette: deep ink background, violet → pink → teal accents -------------------------
BG = "#0c0a16"
SURFACE = "#151225"
SURFACE_2 = "#1d1933"
BORDER = "#2f2952"
TEXT = "#ece9f7"
MUTED = "#9891b8"
DIM = "#6b6590"
VIOLET = "#a78bfa"
PINK = "#f472b6"
TEAL = "#2dd4bf"
BLUE = "#7dd3fc"
GREEN = "#4ade80"
AMBER = "#fbbf24"
RED = "#fb7185"

GRADIENT = (VIOLET, PINK, TEAL)

# ANSI-Shadow style letters, assembled per row so the banner stays aligned.
_LETTERS = {
    "E": ["███████╗", "██╔════╝", "█████╗  ", "██╔══╝  ", "███████╗", "╚══════╝"],
    "V": ["██╗   ██╗", "██║   ██║", "██║   ██║", "╚██╗ ██╔╝", " ╚████╔╝ ", "  ╚═══╝  "],
    "A": [" █████╗ ", "██╔══██╗", "███████║", "██╔══██║", "██║  ██║", "╚═╝  ╚═╝"],
    "L": ["██╗     ", "██║     ", "██║     ", "██║     ", "███████╗", "╚══════╝"],
    "Q": [" ██████╗ ", "██╔═══██╗", "██║   ██║", "██║▄▄ ██║", "╚██████╔╝", " ╚══▀▀═╝ "],
}


def _blend(start: str, end: str, t: float) -> str:
    a, b = Color.parse(start).triplet, Color.parse(end).triplet
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def gradient_color(t: float, stops: tuple[str, ...] = GRADIENT) -> str:
    """Colour at position t (0..1) along a multi-stop gradient."""
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    index = min(int(t), len(stops) - 2)
    return _blend(stops[index], stops[index + 1], t - index)


def gradient_text(text: str, style: str = "bold") -> Text:
    out = Text()
    width = max(len(text) - 1, 1)
    for i, char in enumerate(text):
        out.append(char, style=f"{style} {gradient_color(i / width)}")
    return out


def banner(word: str = "EVALQL") -> Text:
    """The big gradient EvalQL wordmark."""
    rows = ["".join(_LETTERS[letter][row] for letter in word) for row in range(6)]
    width = max(len(row) for row in rows) - 1
    out = Text(no_wrap=True)
    for row_index, row in enumerate(rows):
        for i, char in enumerate(row):
            # Fill blocks with the gradient; the box-drawing "shadow" gets a darker tone.
            colour = gradient_color(i / width)
            out.append(char, style=f"bold {colour}" if char in "█▄▀" else _blend(colour, BG, 0.55))
        if row_index < 5:
            out.append("\n")
    return out


# --- grading and meters ----------------------------------------------------------------------
def grade(value: float | None, higher_is_better: bool = True, good: float = 0.85, ok: float = 0.6) -> str:
    """Colour for a 0..1 rate. For lower-is-better metrics, pass the thresholds as maxima."""
    if value is None:
        return DIM
    if higher_is_better:
        return GREEN if value >= good else AMBER if value >= ok else RED
    return GREEN if value <= good else AMBER if value <= ok else RED


def meter(value: float | None, width: int = 24, colour: str | None = None) -> Text:
    """A smooth horizontal bar for a 0..1 value."""
    if value is None:
        return Text("─" * width, style=DIM)
    value = min(max(value, 0.0), 1.0)
    eighths = round(value * width * 8)
    full, part = divmod(eighths, 8)
    partial = " ▏▎▍▌▋▊▉"[part] if part else ""
    filled = "█" * full + partial
    out = Text(filled, style=colour or grade(value))
    out.append("░" * (width - len(filled)), style=BORDER)
    return out


def pct_text(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"
