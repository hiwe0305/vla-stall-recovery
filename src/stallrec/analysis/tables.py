"""The tables of the paper and its Online Resource 1, and the counts of Fig. 5, as Markdown -> results/tables.md.

python -m stallrec.analysis.tables"""

from __future__ import annotations

import json

from ..config import HELD_OUT, RESULTS, TABLE_ORDER, get_run, protocol, runs
from .statistics import reading

TIMED = (
    ("stay", "Stay in place", "-"),
    ("lift", "Lift the hand", "driven"),
    ("lookback_placed", "150 steps earlier", "placed"),
    ("grip_change_placed", "Last gripper change", "placed"),
    ("home_placed", "Home pose", "placed"),
    ("stage_start_placed", "Pose at the start of the stage", "placed"),
    ("scene_at_stage_start", "Whole scene at the start of the stage", "restored"),
    ("home_driven", "Home pose", "driven"),
    ("stage_start_driven", "Pose at the start of the stage", "driven"),
)
NAMES = {"home": "Home", "requery": "Re-query", "continue": "Continue"}


def interval(d: dict, level: str = "ci95") -> str:
    est = "0.0" if d["est"] == 0 else f"{d['est']:+.1f}"
    return f"{est} [{d[level][0]:.1f}, {d[level][1]:.1f}]"


def table(title: str, header: list[str], rows: list[list]) -> str:
    lines = [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def build(R: dict) -> str:
    t, margin = R["timing"], protocol()["analysis"]["margin_pp"]
    out = [
        table(
            f"Table 1. Going back with perfect timing ({t['n']} failed GR00T episodes)",
            ["Where the robot restarts", "How", "Success (%)", "Gain over staying (pp, 95% CI)"],
            [
                [label, how, t["success"][a], "-" if a == "stay" else interval(t[f"{a}-stay"])]
                for a, label, how in TIMED
            ],
        )
    ]
    rows = []
    for name in TABLE_ORDER:
        r = R["runs"][name]
        d = r["home-requery"]
        rows.append(
            [
                get_run(name).label,
                r["episodes"],
                int(r["base_success"] + 0.5),
                f"{d['n']} ({r['false_alarms']})",
                *(r["success"][a] for a in ("continue", "requery", "home")),
                interval(d),
            ]
        )
    out.append(
        table(
            "Table 2. All eleven runs",
            [
                "Run",
                "Episodes",
                "Base success (%)",
                "Stalls (false)",
                "Continue (%)",
                "Re-query (%)",
                "Home (%)",
                "Home - Re-query (pp, 95% CI)",
            ],
            rows,
        )
    )
    rows = []
    for name, label in (
        ("false_alarm", "False alarms, all runs"),
        ("false_alarm_xr1_heldout", "False alarms, XR-1 on held-out tasks"),
        ("lost", "Lost cases, all runs"),
    ):
        for key, where in (("arrived", "reached home"), ("not_arrived", "stopped short")):
            d = R["by_arrival"][name][key]
            rates = (d["success"][a] for a in ("continue", "requery", "home"))
            rows.append([label, where, d["home-requery"]["n"], *rates, interval(d["home-requery"])])
    out.append(
        table(
            "Table 3. Success by whether the first return came within 10 cm of the start pose",
            ["Stalls", "First return", "n", "Continue (%)", "Re-query (%)", "Home (%)", "Home - Re-query (pp, 95% CI)"],
            rows,
        )
    )
    rows = []
    for name, label in (
        ("all", "All stalls"),
        ("all_without_presoakpan", "All stalls without PreSoakPan"),
        ("lost", "Lost cases"),
        ("uncertain", "Uncertain cases"),
        ("false_alarm", "False alarms"),
        ("false_alarm_groot_and_pi05", "False alarms, GR00T and pi0.5"),
    ):
        d = R["lost_time"][name]
        rates = (d["success"][a] for a in ("requery", "requery_shortened", "home"))
        rows.append([label, d["n"], *rates, interval(d["lost_time"]), interval(d["rest"])])
    out.append(
        table(
            "Table 4. Home - Re-query, split into the time lost and the rest of the return",
            [
                "Stalls",
                "n",
                "Re-query (%)",
                "Re-query, shortened (%)",
                "Home (%)",
                "Lost time (pp, 95% CI)",
                "Rest of the return (pp, 95% CI)",
            ],
            rows,
        )
    )
    rows = []
    for name, label in (
        ("all", "All stalls"),
        ("lost", "Lost cases"),
        ("false_alarm", "False alarms"),
        ("all_without_presoakpan", "All stalls without PreSoakPan"),
    ):
        for key, left in (("under_400", "under 400"), ("400_to_799", "400 to 799"), ("800_or_more", "800 or more")):
            d = R["by_time_left"][name][key]
            rates = (d["success"][a] for a in ("continue", "requery", "home"))
            rows.append([label, left, d["home-requery"]["n"], *rates, interval(d["home-requery"])])
    out.append(
        table(
            "Table S1. Success by the number of steps left at the alarm",
            ["Stalls", "Steps left", "n", "Continue (%)", "Re-query (%)", "Home (%)", "Home - Re-query (pp, 95% CI)"],
            rows,
        )
    )
    rows = []
    for name, run in runs().items():
        if run.main:
            d = R["runs"][name]["-".join(run.main)]
            compared = " - ".join(NAMES[a] for a in run.main)
            result = reading(d, margin, harm_rule=run.main[1] == "requery")
            if name == "gr00t_full":
                # planned over all its episodes, where one without an alarm counts as 0, for the best of the
                # returns; Home was the best. The plan had a rule for a benefit only.
                d, compared = R["first_run_targets"]["planned_all_episodes"], "Best return (Home) - Re-query"
                result = "benefit" if d["est"] >= margin and d["ci95"][0] > 0 else "no benefit shown"
            rows.append(
                [
                    run.label,
                    compared,
                    interval(d, "ci90"),
                    result,
                    f"{R['planned_tests'][name]['p_holm']:.3f}",
                ]
            )
    out.append(
        table(
            "Table S2. The comparison planned for each run, in the order of the runs (first run: all 200 episodes)",
            ["Run", "Planned comparison", "Difference (pp, 90% CI)", "Reading", "Holm-adjusted p"],
            rows,
        )
    )
    for kind, names in (("discovery", [n for n in TABLE_ORDER if n not in HELD_OUT]), ("held-out", HELD_OUT)):
        tasks = get_run(names[0]).tasks
        rows = [
            [
                get_run(n).label,
                *(
                    f"{interval(R['runs'][n]['tasks'][t]).split(' ')[0]} ({R['runs'][n]['tasks'][t]['n']})"
                    for t in tasks
                ),
            ]
            for n in names
        ]
        out.append(
            table(f"Table S3. Home - Re-query by task (pp, stalls in parentheses), {kind} tasks", ["Run", *tasks], rows)
        )
    rows = [
        [
            task,
            "succeeded" if e["original"] else "failed",
            *(f"{e[a][0]} of {e[a][1]}" for a in ("continue", "requery", "home")),
        ]
        for task, e in R["example_stalls"].items()
    ]
    out.append(
        table(
            "Fig. 5. Successful rollouts from the three stalls",
            ["Stall", "Original", "Continue", "Re-query", "Home"],
            rows,
        )
    )
    return "# Tables\n\nWritten by `python -m stallrec.analysis.tables` from results.json.\n\n" + "\n".join(out)


def main() -> None:
    text = build(json.loads((RESULTS / "results.json").read_text()))
    (RESULTS / "tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
