"""Figures 2 to 4: effects from results/results.json."""

from __future__ import annotations

import matplotlib.pyplot as plt

from .style import BAND, GRID, HOME, INK2, MINUS, REQUERY, WIDTH, number, results, save, signed

DISCOVERY = (
    ("gr00t_full", "GR00T, first run"),
    ("gr00t_full_fresh", "GR00T, fresh episodes"),
    ("gr00t_30p", "GR00T, 30% data"),
    ("gr00t_10p", "GR00T, 10% data"),
    ("gr00t_10p_fresh", "GR00T, 10% data, fresh"),
    ("pi05", r"$\pi_{0.5}$"),
    ("reki", "REKI-2B"),
    ("xr1", "XR-1"),
)
HELD_OUT = (
    ("gr00t_full_heldout", "GR00T, held-out tasks"),
    ("gr00t_full_heldout_scene", "GR00T, held-out, scene alarm"),
    ("xr1_heldout", "XR-1, held-out tasks"),
)


def runs() -> str:
    """Figure 2: Home minus Re-query in every run, PreSoakPan apart."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.85))
    fig.subplots_adjust(left=0.31, right=0.985, top=0.9, bottom=0.125)
    ax.axvspan(-5, 5, color=BAND, zorder=0, lw=0)
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    y, positions, labels = 0, [], []

    def mark(d, y, presoakpan):
        color = HOME if presoakpan else INK2
        ax.plot(d["ci95"], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(
            d["est"],
            y,
            "o" if presoakpan else "s",
            ms=6.5 if presoakpan else 5.5,
            mfc=HOME if presoakpan else "white",
            mec=color,
            mew=1.3,
            zorder=3,
        )

    for name, label in DISCOVERY:
        if name == "pi05":
            y += 0.45
        d = results()["runs"][name]
        mark(d["tasks"]["PreSoakPan"], y - 0.17, True)
        mark(d["without_presoakpan"], y + 0.17, False)
        positions.append(y)
        labels.append(f"{label}  ({d['home-requery']['n']})")
        y += 1
    y += 0.45
    for name, label in HELD_OUT:
        d = results()["runs"][name]["home-requery"]
        mark(d, y, False)
        positions.append(y)
        labels.append(f"{label}  ({d['n']})")
        y += 1
    ax.set_yticks(positions, labels)
    ax.set_ylim(y - 0.4, -0.6)
    ax.set_xlim(-25, 41)
    ax.set_xticks(range(-20, 41, 10), [str(v).replace("-", MINUS) if v <= 0 else f"+{v}" for v in range(-20, 41, 10)])
    ax.set_xlabel(f"Home {MINUS} Re-query, percentage points of task success (95% CI)")
    ax.plot([], [], "o-", color=HOME, ms=6.5, lw=1.6, label="PreSoakPan")
    ax.plot([], [], "s-", color=INK2, mfc="white", mew=1.3, ms=5.5, lw=1.6, label="all other tasks in the run")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=2,
        frameon=False,
        fontsize=8,
        borderaxespad=0.2,
        handlelength=2.2,
    )
    ax.spines["left"].set_visible(False)
    return save(fig, "Fig2")


def tap() -> str:
    """Figure 3: GR00T stalls at the tap in three tasks."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.85), sharey=True)
    fig.subplots_adjust(left=0.235, right=0.985, top=0.78, bottom=0.235, wspace=0.08)
    tasks = (
        ("PreSoakPan", "tap is the last step"),
        ("RinseSinkBasin", "two steps follow"),
        ("WashLettuce", "two steps follow"),
    )
    for ax, key, title in zip(axes, ("done", "success"), ("(a)", "(b)")):
        for i, (task, _) in enumerate(tasks):
            d = results()["stalled_stage"]["tap"]["groot"][task]
            q, h, effect = d[f"{key}_requery"], d[f"{key}_home"], d[key]
            ax.plot([q, h], [i, i], color=GRID, lw=3, zorder=1, solid_capstyle="round")
            ax.plot(q, i, "s", ms=6, color=REQUERY, zorder=2)
            ax.plot(h, i, "o", ms=7, color=HOME, zorder=2)
            ax.text(
                h + 1.9,
                i,
                f"{signed(effect['est'])}  [{number(effect['ci95'][0])}, {number(effect['ci95'][1])}]",
                va="center",
                fontsize=7.5,
            )
        ax.set_title(title)
        ax.set_xlim(-0.8, 50)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_ylim(2.5, -0.5)
        ax.set_xlabel("% of rollouts after the alarm")
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(3), [f"{t}\n{n}" for t, n in tasks])
    axes[0].plot([], [], "s", color=REQUERY, ms=6, label="Re-query")
    axes[0].plot([], [], "o", color=HOME, ms=7, label="Home")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.99, 1.01),
        ncol=2,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1.2,
    )
    return save(fig, "Fig3")


def who_gains() -> str:
    """Figure 4: the effect in lost, uncertain and false-alarm stalls, and what each adds to the mean."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 1.95), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.235, right=0.985, top=0.86, bottom=0.225, wspace=0.13)
    R, labels, total = results(), [], 0
    a.axvline(0, color=INK2, lw=0.8)
    b.axvline(0, color=INK2, lw=0.8)
    for i, (group, label) in enumerate((("lost", "Lost"), ("uncertain", "Uncertain"), ("false_alarm", "False alarm"))):
        d, share = R["who_gains"][group]["home-requery"], R["who_gains"][group]["contribution"]
        a.plot(d["ci95"], [i, i], color=HOME, lw=1.8, solid_capstyle="round")
        a.plot(d["est"], i, "o", ms=7, color=HOME, mec="white", mew=0.8)
        a.text(d["est"], i - 0.23, signed(d["est"]), ha="center", va="bottom", fontsize=8)
        labels.append(f"{label}  ({100 * d['n'] / R['counts']['stalls']:.0f}% of stalls)")
        total += share
        b.barh(i, share, height=0.42, color=HOME if share > 0 else REQUERY)
        b.text(
            share + (0.12 if share > 0 else -0.12), i, signed(share), va="center", ha="left" if share > 0 else "right"
        )
    net = R["pools"]["all"]["home-requery"]["est"]
    assert abs(total - net) < 0.15
    b.barh(3, net, height=0.42, color=INK2)
    b.text(net + 0.12, 3, signed(net) + "  net", va="center", weight="bold")
    a.set_yticks(range(3), labels)
    a.set_ylim(3.5, -0.6)
    a.set_xlim(-31.3, 13)
    b.set_yticks([])
    b.set_ylim(3.5, -0.6)
    b.set_xlim(-3.2, 5.6)
    a.set_xticks([-20, -10, 0, 10], [f"{MINUS}20", f"{MINUS}10", "0", "+10"])
    b.set_xticks([-2, 0, 2, 4], [f"{MINUS}2", "0", "+2", "+4"])
    a.set_title("(a)")
    b.set_title("(b)")
    a.set_xlabel(f"Home {MINUS} Re-query (pp, 95% CI)")
    b.set_xlabel("effect \u00d7 share of stalls (pp)")
    a.spines["left"].set_visible(False)
    b.spines["left"].set_visible(False)
    return save(fig, "Fig4")
