"""Figures 1 and 5: real stalls, from the stills and hand paths in assets/stills (made by
stallrec/sim/film.py and stallrec/figures/stills.py)."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from PIL import Image

from ..config import ROOT
from .style import CONTINUE, GOOD, GRID, HOME, INK, INK2, REQUERY, WIDTH, save

STILLS, FONTS = ROOT / "assets/stills", ROOT / "assets/fonts"
ARMS = (("Continue", "continue", CONTINUE), ("Re-query", "requery", REQUERY), ("Home", "home", HOME))
COLOR = {"home": HOME, "requery": REQUERY}


def still(name, arm, t):
    return np.asarray(Image.open(STILLS / f"{name}__{arm}_{t:04d}.jpg"))


def trail(ax, tr, a, b, color, lw=1.6):
    p = np.array(tr["xy"][a : b + 1])
    ax.plot(*p.T, color="white", lw=lw + 1.3, solid_capstyle="round", alpha=0.85)
    ax.plot(*p.T, color=color, lw=lw, solid_capstyle="round")
    ax.plot(*p[-1], "o", ms=3.4, color=color, mec="white", mew=0.7)


def show(ax, im, crop, edge=None, lw=0.8):
    x0, x1, y0, y1 = crop
    ax.imshow(im, interpolation="lanczos")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(edge or INK2)
        s.set_linewidth(lw)


def box(ax, x, y, w, h, fc, ec, lw=0.9, r=0.8, **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, **k))


def arrow(ax, a, b, c=INK2, lw=1.0, s=7, **k):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=s, color=c, lw=lw, shrinkA=0, shrinkB=0, **k))


ICONS = {
    "camera": (0xF030, "fa"),
    "speech": (0xF4AD, "fa"),
    "robot": (0xF544, "fa"),
    "frozen": (0xF2DC, "fa"),
    "dice": (0xF522, "fa"),
    "bell": (0xF0F3, "fa"),
    "home": (0xF015, "fa"),
    "requery": (0xF2F9, "fa"),
    "continue": (0xF04B, "fa"),
    "save": (0xF0C7, "fa"),
    "cut": (0xF0C4, "fa"),
    "eye": (0xF06E, "fa"),
    "arm": (0xF0B46, "mdi"),
    "check": (0xF00C, "fa"),
}
PIC = {"Continue": "continue", "Re-query": "requery", "Home": "home"}
FONT = {
    "fa": FontProperties(fname=str(FONTS / "fa-solid-900.ttf")),
    "mdi": FontProperties(fname=str(FONTS / "mdi6.ttf")),
}


def icon(ax, name, x, y, size, color=INK2, z=8, flip=False):
    """An icon as a filled outline, centred on (x, y). `size` is the larger of its height and width; the axis needs
    equal units."""
    code, f = ICONS[name]
    p = TextPath((0, 0), chr(code), size=100, prop=FONT[f])
    b = p.get_extents()
    k = size / max(b.width, b.height)
    t = Affine2D().translate(-(b.x0 + b.x1) / 2, -(b.y0 + b.y1) / 2).scale(-k if flip else k, k).translate(x, y)
    ax.add_patch(PathPatch(t.transform_path(p), fc=color, ec="none", lw=0, zorder=z))


def badge(ax, name, x, y, color, r=2.0, z=8):
    ax.add_patch(Circle((x, y), r, fc=color, ec="white", lw=1.2, zorder=z))
    icon(ax, name, x + (0.12 * r if name == "continue" else 0), y, 1.05 * r, "white", z + 1)


def protocol() -> str:
    """Figure 1: what each arm does, and one stall continued in three ways."""
    height, top = 5.86, 2.96  # in; the upper `top` inches hold panel a
    fig = plt.figure(figsize=(WIDTH, height))
    _arms_diagram(fig, height, top)
    _three_futures(fig, height, top)
    return save(fig, "Fig1")


def _arms_diagram(fig, H, top):
    """Panel a: the loop of the policy, then the three arms in time."""
    ax = fig.add_axes([0, 1 - top / H, 1, top / H])
    lim = 100 * top / WIDTH
    ax.set_xlim(0, 100)
    ax.set_ylim(0, lim)
    ax.axis("off")
    ax.text(0.6, lim - 1.3, "(a)", weight="bold", fontsize=8.5, va="center")
    F = 7.6
    TINT = {"Continue": "#dcdad4", "Re-query": "#f8c9b6", "Home": "#bcd5f4"}

    def cells(x, y, n, fc, cw=1.62, ch=3.2):
        for k in range(n):
            box(ax, x + k * cw + 0.12, y - ch / 2, cw - 0.24, ch, fc, "none", 0, 0.35, zorder=3)
        return x + n * cw

    def query(x, y):
        ax.add_patch(Circle((x, y), 1.6, fc=INK, ec="white", lw=0.8, zorder=6))
        ax.text(x, y - 0.08, "Q", color="white", weight="bold", fontsize=F, ha="center", va="center", zorder=7)

    def label(x, y, name, text, **k):
        """icon and text, centred together on x"""
        t = ax.text(x + 1.35, y, text, fontsize=F, ha="center", va="center", **{"color": INK2, **k})
        w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi / WIDTH * 100
        icon(ax, name, x + 1.35 - w / 2 - 1.65, y + 0.05, 2.1, k.get("color", INK2))

    # the loop: look, query, act
    box(ax, 0.6, 27.2, 98.8, 15.2, "#f5f4f0", "none", 0, 1.2, zorder=0)
    yl, OLD = 34.6, "#8d8c87"
    for k, v in enumerate(("agentview_left", "agentview_right", "eye_in_hand")):
        x = 3 + 7.1 * k
        ax.imshow(
            np.asarray(Image.open(STILLS / f"PreSoakPan_051__{v}_1000.jpg")),
            extent=(x, x + 6.7, yl - 3.35, yl + 3.35),
            interpolation="lanczos",
            zorder=3,
        )
        ax.add_patch(Rectangle((x, yl - 3.35), 6.7, 6.7, fc="none", ec="white", lw=1.0, zorder=4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, lim)
    ax.set_aspect("auto")
    yt = yl + 5.4
    label(8.6, yt, "camera", "cameras")
    label(19.4, yt, "speech", "instruction")
    arrow(ax, (24.6, yl), (37.4, yl))
    query(30.8, yl)
    ax.text(30.8, yt, "query", fontsize=F, color=INK2, ha="center", va="center")
    box(ax, 37.6, yl - 3.6, 25.4, 7.2, "#dfe6ef", "#5b7390", 1.0, 1.0, zorder=3)
    icon(ax, "robot", 41.8, yl + 0.1, 4.6, "#3f5a7a")
    ax.text(45.6, yl + 1.25, "VLA policy", weight="bold", fontsize=8.5, va="center", zorder=5)
    ax.text(48.0, yl - 1.5, "weights frozen", fontsize=F, va="center", color=INK2, zorder=5)
    icon(ax, "frozen", 46.6, yl - 1.45, 1.9, "#4a86c5")
    label(50.3, yt, "dice", "random noise")
    arrow(ax, (63.2, yl), (69.4, yl))
    xe = cells(70, yl, 16, "#5b7390")
    label((70 + xe) / 2, yt, "arm", "chunk of 16 actions")
    ax.plot([xe - 0.8, xe - 0.8, 13.45], [yl - 1.9, yl - 5.6, yl - 5.6], color=INK2, lw=1.0, solid_joinstyle="round")
    arrow(ax, (13.45, yl - 5.64), (13.45, yl - 3.5))
    ax.text(
        50.3,
        yl - 5.6,
        "         carry out the chunk, then look again ",
        fontsize=F,
        color=INK2,
        ha="center",
        va="center",
        bbox=dict(fc="#f5f4f0", ec="none", pad=1),
        zorder=5,
    )
    icon(ax, "eye", 36.4, yl - 5.55, 2.3)

    # one past, three continuations; time runs to the right
    rows = (("Continue", CONTINUE, 20.4), ("Re-query", REQUERY, 12.2), ("Home", HOME, 4.0))
    ym, x0 = rows[1][2], 42.5
    query(3.4, ym)
    xa = cells(5.7, ym, 8, OLD)
    xa += 0.35
    ax.plot([xa, xa], [ym - 2.7, ym + 3.2], color=INK, lw=1.5, zorder=5)
    badge(ax, "bell", xa, ym + 4.6, "#c0392b", 2.0)
    ax.text(xa - 2.8, ym + 4.6, "stall alarm", weight="bold", fontsize=8.5, ha="right", va="center")
    label(10.6, ym - 4.5, "save", "state saved here")
    for lab, c, y in rows:
        ax.plot(
            [xa + 0.4, 26.4, 26.4, x0 - 0.8],
            [ym, ym, y, y],
            color=c,
            lw=2,
            solid_joinstyle="round",
            zorder=2 if lab == "Re-query" else 1,
        )
        badge(ax, PIC[lab], 26.4, y, c, 2.3)
        ax.text(x0 - 1.8, y + 0.7, lab, weight="bold", fontsize=8.5, ha="right", va="bottom")

    y, up = rows[0][2], 3.0
    x = cells(x0, y, 8, OLD)
    ax.text((x0 + x) / 2, y + up, "finish the chunk", ha="center", va="center", fontsize=F)
    query(x + 2.0, y)
    e1 = cells(x + 4.0, y, 12, TINT["Continue"])
    ax.text((x + 4 + e1) / 2, y + up, "new chunk", ha="center", va="center", fontsize=F)
    y = rows[1][2]
    query(x0 + 1.5, y)
    e2 = cells(x0 + 3.5, y, 16, TINT["Re-query"])
    label((x0 + 3.5 + e2) / 2, y + up, "cut", "drop the rest, new chunk at once", color=INK)
    y = rows[2][2]
    ax.add_patch(
        FancyBboxPatch(
            (x0 + 0.1, y - 1.6),
            22,
            3.2,
            boxstyle="round,pad=0,rounding_size=0.6",
            fc="white",
            ec=HOME,
            lw=0.9,
            hatch="////",
            zorder=3,
            alpha=0.55,
        )
    )
    ax.add_patch(Circle((x0 + 11, y), 2.1, fc="white", ec=HOME, lw=0.9, zorder=5))
    icon(ax, "arm", x0 + 11, y, 2.9, HOME)
    label(x0 + 11, y + up + 0.2, "cut", "drop the rest, drive home", color=INK)
    query(x0 + 24.1, y)
    e3 = cells(x0 + 26.1, y, 6, TINT["Home"])
    ax.text((x0 + 26.1 + e3) / 2 + 1, y + up + 0.2, "new chunk", ha="center", va="center", fontsize=F)
    for (_, _, v), q in zip(rows, (e1, e2, e3)):
        for k in range(3):
            ax.add_patch(Circle((q + 1.2 + 0.9 * k, v), 0.2, fc=INK2, ec="none", zorder=3))
    # what each difference measures
    xb = 83.4
    for a, b, t in ((0, 1, "effect of\ninterrupting"), (1, 2, "effect of\nthe return")):
        ya, yb_ = rows[a][2] - (0.7 if a else 0), rows[b][2] + (0.7 if b == 1 else 0)
        ax.plot([xb, xb + 1.2, xb + 1.2, xb], [ya, ya, yb_, yb_], color=INK, lw=1.1, solid_joinstyle="miter")
        box(ax, xb + 2.2, (ya + yb_) / 2 - 2.5, 13.8, 5.0, "#f5f4f0", "none", 0, 0.9, zorder=2)
        ax.text(xb + 9.1, (ya + yb_) / 2, t, fontsize=8.2, weight="bold", va="center", ha="center", zorder=3)


def _three_futures(fig, H, top):
    """Panel b: stills of one stall and of its three continuations."""
    name = "PreSoakPan_051"
    tr = json.loads((STILLS / f"{name}.json").read_text())
    yb = 1 - top / H
    fig.text(0.006, yb - 0.018, "(b)", weight="bold", fontsize=8.5, va="center")
    crop = (190, 900, 45, 577)
    fw, gap = 0.171, 0.0065
    fh = fw * WIDTH * 532 / 710 / H
    xs = [0.997 - (4 - i) * fw - (3 - i) * gap for i in range(4)]
    ys = [yb - 0.042 - (i + 1) * fh - i * 0.0085 for i in range(3)]
    for x, t in zip(xs, ("step 1,060", "step 1,200", "step 1,319", "step 2,400 (limit)")):
        fig.text(x + fw / 2, yb - 0.026, t, ha="center", va="center", fontsize=7.5, color=INK2)
    cuts = ((1000, 1060), (1080, 1200), (1200, 1319), (2280, 2400))
    for (_, arm, c), y in zip(ARMS, ys):
        for i, (a, b) in enumerate(cuts):
            q = fig.add_axes([xs[i], y, fw, fh])
            if arm == "home" and i == 3:
                q.axis("off")
                q.set_xlim(0, 1)
                q.set_ylim(0, 1)
                q.text(0.5, 0.64, "✓", fontsize=22, color=GOOD, ha="center", va="center", family="DejaVu Sans")
                q.text(0.5, 0.3, "tap on, task done\nat step 1,319", fontsize=7.5, ha="center", va="center")
                continue
            show(q, still(name, arm, b), crop, c, 1.5)
            trail(q, tr[arm], a, b, c)
            q.add_patch(Circle(tr[arm]["target_xy"], 34, fc="none", ec="white", lw=2.0))
            q.add_patch(Circle(tr[arm]["target_xy"], 34, fc="none", ec=INK, lw=0.9))
            if i == 3:
                q.text(
                    0.965,
                    0.05,
                    "✗ tap still off",
                    transform=q.transAxes,
                    fontsize=7.5,
                    ha="right",
                    va="bottom",
                    family=["Liberation Sans", "DejaVu Sans"],
                    bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.92),
                )
    lw_ = xs[0] - 0.108
    lh = lw_ * WIDTH * 532 / 710 / H
    ly = ys[1] + fh / 2 - lh / 2
    q = fig.add_axes([0.006, ly, lw_, lh])
    show(q, still(name, "original", 1000), crop, INK, 1.1)
    trail(q, tr["original"], 900, 1000, INK)
    q.add_patch(Circle(tr["original"]["target_xy"], 34, fc="none", ec="white", lw=2.0))
    q.add_patch(Circle(tr["original"]["target_xy"], 34, fc="none", ec=INK, lw=0.9))
    fig.text(0.006 + lw_ / 2, ly + lh + 0.012, "alarm, step 1,000", ha="center", va="bottom", weight="bold", fontsize=8)
    fig.text(
        0.006 + lw_ / 2,
        ly - 0.012,
        "circle: tap handle\nline: path of the hand",
        ha="center",
        va="top",
        fontsize=6.8,
        color=INK2,
    )
    ov = fig.add_axes([0, 0, 1, 1], zorder=-1)
    ov.set_xlim(0, 1)
    ov.set_ylim(0, 1)
    ov.axis("off")
    for (lab, _, c), y in zip(ARMS, ys):
        ym = y + fh / 2
        xl = 0.006 + lw_
        ov.plot(
            [xl, xl + 0.011, xl + 0.011, xs[0]],
            [ys[1] + fh / 2, ys[1] + fh / 2, ym, ym],
            color=c,
            lw=2,
            solid_joinstyle="round",
            zorder=1 if lab != "Re-query" else 2,
        )
        fig.text(xs[0] - 0.009, ym + 0.006, lab, ha="right", va="bottom", weight="bold", fontsize=8.5)
    ic = fig.add_axes([0, 0, 1, 1], zorder=10)
    ic.set_xlim(0, 100)
    ic.set_ylim(0, 100 * H / WIDTH)
    ic.axis("off")
    for (lab, _, c), y in zip(ARMS, ys):
        badge(ic, PIC[lab], 100 * xs[0] + 2.6, 100 * H / WIDTH * (y + fh) - 2.6, c, 1.9)
    badge(ic, "bell", 100 * (0.006 + lw_) - 2.6, 100 * H / WIDTH * (ly + lh) - 2.6, "#c0392b", 1.9)


# name, task, measured gap, step limit, alarm, crop, stills (arm, step, caption)
EPISODES = (
    (
        "PreSoakPan_051",
        "PreSoakPan",
        "fingers to tap",
        2400,
        1000,
        (290, 810, 60, 545),
        (
            ("original", 450, "pan and sponge in"),
            ("original", 1000, "alarm, tap still off"),
            ("requery", 1319, "still hovering"),
            ("home", 1124, "back home"),
            ("home", 1296, "reaches the handle"),
            ("home", 1319, "tap on, done"),
        ),
    ),
    (
        "LoadDishwasher_018",
        "LoadDishwasher",
        "fingers to cup",
        1800,
        913,
        (325, 825, 165, 631),
        (
            ("original", 420, "bowl onto the rack"),
            ("original", 913, "alarm"),
            ("home", 926, "arm tips the cup"),
            ("home", 1146, "return gives up"),
            ("requery", 1120, "cup onto the rack"),
            ("requery", 1300, "shut, bowl fell off"),
        ),
    ),
    (
        "ScrubCuttingBoard_045",
        "ScrubCuttingBoard",
        "sponge to board",
        1200,
        870,
        (320, 730, 118, 500),
        (
            ("original", 300, "scrubbing"),
            ("original", 870, "alarm"),
            ("original", 966, "left alone: done"),
            ("requery", 1127, "done, but later"),
            ("home", 964, "taken off the board"),
            ("home", 1200, "never lets go"),
        ),
    ),
)


def examples() -> str:
    """Figure 5: a stall rescued, one blocked and one broken by the return."""
    H = 7.7
    fig = plt.figure(figsize=(WIDTH, H))
    L, R = 0.088, 0.977
    fw = (R - L - 5 * 0.006) / 6
    bh = 1 / 3
    for e, (name, task, what, end, alarm, crop, shots) in enumerate(EPISODES):
        tr = json.loads((STILLS / f"{name}.json").read_text())
        top = 1 - e * bh
        fig.text(0.004, top - 0.013, f"({'abc'[e]})", weight="bold", fontsize=8.5, va="center")
        fig.text(0.036, top - 0.0133, task, fontsize=8, color=INK2, va="center")
        fh = fw * WIDTH * (crop[3] - crop[2]) / (crop[1] - crop[0]) / H
        yf = top - 0.0245 - fh
        for i, (arm, t, cap) in enumerate(shots):
            c = COLOR.get(arm, INK)
            q = fig.add_axes([L + i * (fw + 0.006), yf, fw, fh])
            show(q, still(name, arm, t), crop, c, 1.4)
            trail(q, tr[arm], max(0, t - 100, alarm if arm != "original" else 0), t, c, 1.2)
            q.text(
                0.035,
                0.955,
                str(i + 1),
                transform=q.transAxes,
                fontsize=7.5,
                weight="bold",
                ha="left",
                va="top",
                color="white",
                bbox=dict(boxstyle="circle,pad=0.18", fc=c, ec="white", lw=0.6),
            )
            q.set_xlabel(cap, fontsize=6.9, labelpad=2, color=INK)
        ch, yc = 0.088, yf - 0.045 - 0.088
        g = fig.add_axes([L, yc, R - L, ch])
        for x in tr["home"]["returns"]:
            g.axvspan(x["t"], x["t"] + x["steps"], fc="#e4eefb", ec=HOME, lw=0, hatch="////", alpha=0.75, zorder=0)
        for arm, c, lw, z in (("original", INK, 1.1, 3), ("requery", REQUERY, 1.2, 2), ("home", HOME, 1.6, 4)):
            p = np.array([v for v in tr[arm]["gap"] if arm == "original" or v[0] >= alarm])
            g.plot(*p.T, color=c, lw=lw, zorder=z)
            if tr[arm]["success"]:
                g.plot(*p[-1], "*", ms=10, color=GOOD, mec="white", mew=0.6, zorder=6, clip_on=False)
            elif tr[arm]["end"] == end:
                g.plot(*p[-1], "x", ms=5, color=c, mew=1.4, zorder=6, clip_on=False)
        g.axvline(alarm, color=INK, lw=1)
        hi = max(v[1] for a in ("original", "requery", "home") for v in tr[a]["gap"])
        g.set_xlim(0, end)
        g.set_ylim(-0.04 * hi, 1.08 * hi)
        order = sorted(range(6), key=lambda i: shots[i][1])
        at = np.array([shots[i][1] / end for i in order])
        for _ in range(200):  # push the numbers apart
            for j in range(5):
                d = 0.0205 - (at[j + 1] - at[j])
                if d > 0:
                    at[j] -= d / 2
                    at[j + 1] += d / 2
        for i, x in zip(order, at):
            arm, t, _ = shots[i]
            c = COLOR.get(arm, INK)
            g.plot([t, t], [0, 1.08 * hi], color=c, lw=0.6, ls=(0, (2, 2)), zorder=0.5)
            g.annotate(
                str(i + 1),
                (t / end, 1.0),
                (x, 1.13),
                xycoords="axes fraction",
                textcoords="axes fraction",
                fontsize=6.6,
                weight="bold",
                color="white",
                ha="center",
                va="center",
                bbox=dict(boxstyle="circle,pad=0.16", fc=c, ec="none"),
                arrowprops=dict(arrowstyle="-", color=c, lw=0.7, shrinkA=0, shrinkB=0),
            )
        g.set_ylabel(what.replace(" to ", " to\n") + " (cm)", fontsize=6.8, labelpad=2)
        g.tick_params(labelsize=7, pad=2)
        g.set_xticklabels([])
        g.grid(axis="y", color=GRID, lw=0.4)
        g.set_axisbelow(True)
        b = fig.add_axes([L, yc - 0.0285, R - L, 0.024])
        for k, (arm, c) in enumerate((("original", INK2), ("requery", REQUERY), ("home", HOME))):
            v = np.array(tr[arm]["grip"], int)
            s0 = 0 if arm == "original" else alarm
            v[:s0] = 0
            d = np.flatnonzero(np.diff(np.r_[0, v, 0]))
            b.broken_barh([(s, f - s) for s, f in zip(d[::2], d[1::2])], (2.1 - k, 0.72), color=c, lw=0)
            b.plot([s0, len(v)], [2.1 - k] * 2, color=c, lw=0.6)
        b.axvline(alarm, color=INK, lw=1)
        b.set_xlim(0, end)
        b.set_ylim(0, 2.95)
        b.set_yticks([])
        b.text(
            -0.008,
            0.5,
            "gripper\nclosed",
            transform=b.transAxes,
            ha="right",
            va="center",
            fontsize=6.6,
            linespacing=0.95,
        )
        b.tick_params(labelsize=7, pad=2)
        b.spines["left"].set_visible(False)
        b.text(-0.008, -0.2, "step", transform=b.transAxes, ha="right", va="top", fontsize=7, color=INK2)
        b.set_xticks(range(0, end + 1, 200 if end < 2000 else 400))
        g.set_xticks(b.get_xticks())
        g.set_xticklabels([])
    lab = [
        plt.Line2D([], [], color=INK, lw=1.3),
        plt.Line2D([], [], color=REQUERY, lw=1.4),
        plt.Line2D([], [], color=HOME, lw=1.8),
        Rectangle((0, 0), 1, 1, fc="#e4eefb", ec=HOME, hatch="////", lw=0),
    ]
    fig.legend(
        lab,
        ["original episode", "Re-query", "Home", "return motion"],
        loc="upper right",
        bbox_to_anchor=(1.0, 1.004),
        ncol=4,
        frameon=False,
        fontsize=7.5,
        handlelength=1.6,
        columnspacing=1.2,
        handletextpad=0.5,
    )
    return save(fig, "Fig5")
