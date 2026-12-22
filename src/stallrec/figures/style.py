"""Colours, lettering and output shared by the figures. Drawn 6.5 in wide; at the 174 mm of the
journal the smallest lettering is about 8 pt."""

from __future__ import annotations

import json
from functools import cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text

from ..config import RESULTS

HOME, REQUERY, CONTINUE = "#2a78d6", "#eb6834", "#8a8984"
INK, INK2, GRID, BAND, GOOD = "#1a1a19", "#5c5b57", "#dddcd7", "#f0efec", "#1a7f37"
WIDTH = 6.5  # in
MIN_PT = 7.6
MINUS = "\u2212"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.edgecolor": INK2,
        "axes.linewidth": 0.7,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)


@cache
def results() -> dict:
    path = RESULTS / "results.json"
    if not path.exists():
        raise SystemExit("run python -m stallrec.analysis.results first")
    return json.loads(path.read_text())


def signed(v: float) -> str:
    return f"{v:+.1f}".replace("-", MINUS)


def number(v: float) -> str:
    return f"{v:.1f}".replace("-", MINUS)


def save(fig, name: str) -> str:
    for t in fig.findobj(Text):
        if t.get_text() and t.get_fontsize() < MIN_PT and not t.get_text().isdigit():
            t.set_fontsize(MIN_PT)
    path = RESULTS / "figures" / f"{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600)
    plt.close(fig)
    return str(path)
