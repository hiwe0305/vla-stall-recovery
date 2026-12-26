"""Every number quoted in the paper -> results/results.json.

  python -m stallrec.analysis.results

Differences are Home minus Re-query unless a key says otherwise. Except in `timing`, each interval
resamples the starting scenes. `post hoc` analyses are marked as such in the paper."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import numpy as np

from ..config import AUDIT, GROOT_DISCOVERY, HELD_OUT, OTHER_POLICIES, RESULTS, get_run, protocol, runs
from ..records import load_episodes, load_rollouts, valid
from ..stages import completed_by, stage_medians
from .stalls import ARMS, Stall, by_stall, load_audit
from .statistics import (
    beta_binomial,
    bootstrap,
    bootstrap_difference,
    cluster_t,
    equal_weight,
    holm,
    p_values,
    pct,
    slope_within,
)

TAP = "turn_on_sink_water"
ARRIVED_M = 0.1
STEPS_LEFT = {"under_400": (0, 400), "400_to_799": (400, 800), "800_or_more": (800, 10**9)}


def success(s: Stall, arm: str) -> float:
    return s.success(arm)


def stage_done(s: Stall, arm: str) -> float:
    return s.stage_done(arm)


def diff(stalls, a="home", b="requery", outcome=success) -> dict:
    return bootstrap([outcome(s, a) - outcome(s, b) for s in stalls], [s.scene for s in stalls])


def rate(stalls, arm, outcome=success) -> float:
    return pct(np.mean([outcome(s, arm) for s in stalls]))


def comparisons(stalls) -> dict:
    return {
        "home-requery": diff(stalls),
        "home-continue": diff(stalls, "home", "continue"),
        "requery-continue": diff(stalls, "requery", "continue"),
        "success": {a: rate(stalls, a) for a in ARMS},
    }


def presoak(s: Stall) -> bool:
    return s.task == "PreSoakPan"


def other(s: Stall) -> bool:
    return not presoak(s)


def groot(s: Stall) -> bool:
    """GR00T on the discovery tasks."""
    return s.run in GROOT_DISCOVERY


# ------------------------------------------------------------------------------------ the audit


def counts(S) -> dict:
    heldout = [{(s.task, s.scene) for s in S if s.run == r} for r in ("gr00t_full_heldout", "gr00t_full_heldout_scene")]
    episodes = {(get_run(s.run).episodes_of or s.run, s.task, s.scene) for s in S}
    replays = [
        r
        for run in runs().values()
        for study in ("rollouts", "timed", "first_replay")
        for r in load_rollouts(run, study)
    ]
    return {
        "stalls": len(S),
        "scenes": len({s.scene for s in S}),
        "kitchens": len({s.kitchen for s in S}),
        "episodes": len(episodes),
        "in_both_heldout_runs": len(heldout[0] & heldout[1]),
        "groups": dict(Counter(s.group for s in S)),
        "groot_share": pct(np.mean([s.run not in OTHER_POLICIES for s in S])),
        "replays": len(replays),
        "failed_replays": sum(not r["replay_ok"] and "error" not in r for r in replays),
        "stopped_on_error": sum("error" in r for r in replays),
    }


def per_run(S) -> dict:
    out = {}
    for name in AUDIT:
        run, T = get_run(name), [s for s in S if s.run == name]
        recs = [r for v in load_episodes(run).values() for r in v]
        out[name] = {
            "episodes": len(recs),
            "base_success": pct(np.mean([r["success"] for r in recs])),
            "false_alarms": sum(s.original_success for s in T),
            **comparisons(T),
            "original-continue": bootstrap(
                [s.original_success - s.success("continue") for s in T], [s.scene for s in T]
            ),
            "tasks": {t: diff([s for s in T if s.task == t]) for t in run.tasks},
        }
        if name not in HELD_OUT:
            out[name]["without_presoakpan"] = diff([s for s in T if other(s)])
    return out


def pooled(S) -> dict:
    """Pools over runs (post hoc)."""
    later = ("gr00t_full_heldout", "gr00t_full_fresh", "gr00t_10p_fresh")
    after_first = GROOT_DISCOVERY[1:]
    pools = {
        "all": lambda s: True,
        "first_ten_runs": lambda s: s.run != "xr1_heldout",
        "without_first_run": lambda s: s.run != "gr00t_full",
        "without_first_run_and_presoakpan": lambda s: s.run != "gr00t_full" and other(s),
        "all_without_presoakpan": other,
        "all_without_groot_presoakpan": lambda s: not (groot(s) and presoak(s)),
        "full_data_heldout_and_fresh": lambda s: s.run in later[:2],
        "later_confirmations": lambda s: s.run in later,
        "later_confirmations_without_presoakpan": lambda s: s.run in later and other(s),
        "groot": lambda s: s.run not in OTHER_POLICIES,
        "groot_10p": lambda s: s.run in ("gr00t_10p", "gr00t_10p_fresh"),
        "groot_presoakpan": lambda s: groot(s) and presoak(s),
        "groot_other_discovery_tasks": lambda s: groot(s) and other(s),
        "groot_presoakpan_after_first_run": lambda s: s.run in after_first and presoak(s),
        "groot_other_after_first_run": lambda s: s.run in after_first and other(s),
        "groot_presoakpan_earlier_stages": lambda s: groot(s) and presoak(s) and s.stages_left > 1,
        "groot_other_last_stage": lambda s: groot(s) and other(s) and s.stages_left == 1,
        "other_policies": lambda s: s.run in OTHER_POLICIES,
        "other_policies_presoakpan": lambda s: s.run in OTHER_POLICIES and presoak(s),
        "heldout_without_scrubcuttingboard": lambda s: s.run == "gr00t_full_heldout" and s.task != "ScrubCuttingBoard",
    }
    return {k: comparisons([s for s in S if f(s)]) for k, f in pools.items()}


def first_requery(s: Stall, n: int = 2) -> Stall:
    """The stall with only its first Re-query rollouts; xr1_heldout has four, the other runs two."""
    return replace(s, rollouts={**s.rollouts, "requery": s.rollouts["requery"][:n]})


def who_gains(S) -> dict:
    """Lost, uncertain and false-alarm stalls (post hoc)."""
    out = {}
    for g in ("lost", "uncertain", "false_alarm"):
        T = [s for s in S if s.group == g]
        share = sum(s.success("home") - s.success("requery") for s in T) / len(S)
        out[g] = {**comparisons(T), "contribution": pct(share, 2)}
    lost = [s for s in S if s.group == "lost"]
    false = [s for s in S if s.group == "false_alarm"]
    # sensitivity: "lost" defined by two of the four Continue rollouts only
    two = [
        first_requery(s)
        for s in S
        if not s.original_success
        and len(s.rollouts["continue"]) == 4
        and not any(r["success"] for r in s.rollouts["continue"][2:])
    ]
    out["checks"] = {
        "lost_without_presoakpan": comparisons([s for s in lost if other(s)]),
        "lost_other_discovery_tasks": diff([s for s in lost if other(s) and s.run not in HELD_OUT]),
        "lost_heldout": diff([s for s in lost if s.run in HELD_OUT]),
        "lost_without_reki": diff([s for s in lost if s.run != "reki"]),
        "lost_by_rollouts_3_and_4": diff(two),
        "original_failed": comparisons([s for s in S if not s.original_success]),
        "false_alarm_first_ten_runs": comparisons([s for s in false if s.run != "xr1_heldout"]),
        "false_alarm_without_scrubcuttingboard": diff([s for s in false if s.task != "ScrubCuttingBoard"]),
        "false_alarm_gripper": diff([s for s in false if s.run != "gr00t_full_heldout_scene"]),
        "false_alarm_scene": diff([s for s in false if s.run == "gr00t_full_heldout_scene"]),
        "false_alarm_continue_always_succeeds": pct(np.mean([s.success("continue") == 1 for s in false])),
    }
    return out


def xr1_heldout(S) -> dict:
    """The last run: false alarms and failures apart, and Re-query as in the other runs."""
    T = [s for s in S if s.run == "xr1_heldout"]
    return {
        "false_alarm": comparisons([s for s in T if s.original_success]),
        "original_failed": comparisons([s for s in T if not s.original_success]),
        "first_two_requery": diff([first_requery(s) for s in T]),
        "stopped_more_than_10cm_short": pct(np.mean([s.return_error > ARRIVED_M for s in T])),
    }


def by_arrival(S) -> dict:
    """Whether the first return came within 10 cm of the start pose (post hoc, and measured after the alarm)."""
    groups = {
        "false_alarm": lambda s: s.group == "false_alarm",
        "false_alarm_xr1_heldout": lambda s: s.group == "false_alarm" and s.run == "xr1_heldout",
        "lost": lambda s: s.group == "lost",
    }
    return {
        name: {
            "arrived": comparisons([s for s in S if keep(s) and s.return_error <= ARRIVED_M]),
            "not_arrived": comparisons([s for s in S if keep(s) and s.return_error > ARRIVED_M]),
        }
        for name, keep in groups.items()
    }


def by_time_left(S) -> dict:
    """Steps left before the deadline at the alarm (post hoc; the cut points were chosen after seeing the data)."""
    groups = {
        "all": lambda s: True,
        "lost": lambda s: s.group == "lost",
        "false_alarm": lambda s: s.group == "false_alarm",
        "all_without_presoakpan": other,
    }
    out = {}
    for name, keep in groups.items():
        T = [s for s in S if keep(s)]
        out[name] = {
            b: comparisons([s for s in T if lo <= s.horizon - s.alarm < hi]) for b, (lo, hi) in STEPS_LEFT.items()
        }
        out[name]["per_400_steps_within_task"] = slope_within(
            [s.success("home") - s.success("requery") for s in T],
            [(s.horizon - s.alarm) / 400 for s in T],
            [s.task for s in T],
            [s.scene for s in T],
        )
    return out


def requery_shortened(s: Stall) -> float:
    """Success of Re-query if its deadline came earlier by the mean duration of the first return at this stall:
    an estimate of waiting in place that long and then querying."""
    return float(
        np.mean([bool(r["success"]) and r["success_step"] + s.return_steps <= s.horizon for r in s.rollouts["requery"]])
    )


def lost_time(S) -> dict:
    """Home minus Re-query, split into the time the return takes and the rest of the return (post hoc).
    Assumes that the scene stays still during the wait and that the policy then acts as it did without one."""
    history = ("reki", "xr1", "xr1_heldout")  # these policies also use past observations
    groups = {
        "all": lambda s: True,
        "all_without_presoakpan": other,
        "groot_presoakpan": lambda s: groot(s) and presoak(s),
        "lost": lambda s: s.group == "lost",
        "uncertain": lambda s: s.group == "uncertain",
        "false_alarm": lambda s: s.group == "false_alarm",
        "lost_groot_and_pi05": lambda s: s.group == "lost" and s.run not in history,
        "false_alarm_groot_and_pi05": lambda s: s.group == "false_alarm" and s.run not in history,
    }
    out = {}
    for name, keep in groups.items():
        T = [s for s in S if keep(s)]
        short, scenes = [requery_shortened(s) for s in T], [s.scene for s in T]
        out[name] = {
            "n": len(T),
            "success": {
                "requery": rate(T, "requery"),
                "requery_shortened": pct(np.mean(short)),
                "home": rate(T, "home"),
            },
            "lost_time": bootstrap([v - s.success("requery") for v, s in zip(short, T)], scenes),
            "rest": bootstrap([s.success("home") - v for v, s in zip(short, T)], scenes),
        }
    return out


def lost_label(S) -> dict:
    """How far the label "lost" depends on having four Continue rollouts (post hoc)."""
    four = [s for s in S if not s.original_success and len(s.rollouts["continue"]) == 4]

    def wins_in_last(s: Stall, k: int) -> int:
        return sum(bool(r["success"]) for r in s.rollouts["continue"][4 - k :])

    wins = Counter(wins_in_last(s, 4) for s in four)
    a, b = beta_binomial(wins, 4)
    chance = np.random.default_rng(0).beta(a, b + 4, 1_000_000)  # of a stall without a success in four
    return {
        # the label from the last k Continue rollouts, the gain from the first two Re-query rollouts
        "gain_by_continue_rollouts": {
            str(k): diff([first_requery(s) for s in four if not wins_in_last(s, k)]) for k in (1, 2, 3, 4)
        },
        "stalls_by_continue_successes": {str(k): wins[k] for k in sorted(wins)},
        "beta_binomial": {
            "a": round(a, 3),
            "b": round(b, 3),
            "mean_if_no_success": pct(a / (a + b + 4)),
            "above_10_percent": pct((chance > 0.1).mean()),
            "above_20_percent": pct((chance > 0.2).mean()),
        },
    }


def one_intervention(S) -> dict:
    """Rollouts that needed a second intervention count as failures, in both arms (post hoc)."""

    def once(s: Stall, arm: str) -> float:
        return float(np.mean([bool(r["success"]) and len(r["recoveries"]) <= 1 for r in s.rollouts[arm]]))

    groups = {"all": S, **{g: [s for s in S if s.group == g] for g in ("lost", "false_alarm")}}
    return {name: diff(T, outcome=once) for name, T in groups.items()}


def planned_tests(S) -> dict:
    """The planned comparison of each run with a Holm correction over all of them. The correction was
    not part of the plans. The first run also counts its episodes without an alarm, as a difference of 0."""
    raw = {}
    for name, run in runs().items():
        if run.main:
            a, b = run.main
            T = [s for s in S if s.run == name]
            values, scenes = [s.success(a) - s.success(b) for s in T], [s.scene for s in T]
            if name == "gr00t_full":
                rest = sum(len(v) for v in load_episodes(run).values()) - len(T)
                values, scenes = values + [0.0] * rest, scenes + [("no alarm", i) for i in range(rest)]
            raw[name] = p_values(values, scenes, protocol()["analysis"]["margin_pp"] / 100)
    zero, equal = (holm({k: v[i] for k, v in raw.items()}) for i in (0, 1))
    return {
        k: {
            "p": round(v[0], 4),
            "p_holm": round(zero[k], 3),
            "p_equivalence": round(v[1], 4),
            "p_equivalence_holm": round(equal[k], 3),
        }
        for k, v in raw.items()
    }


def stalled_stage(S) -> dict:
    """What happens to the stage the robot stalled in: lost stalls on the discovery tasks, and all
    stalls at the tap (post hoc)."""
    lost = [s for s in S if s.run not in HELD_OUT and s.group == "lost"]
    draws = np.array(
        [
            (r["recoveries"][0]["pos_err_m"] <= ARRIVED_M, r["completed_stages"] > s.stage, r["success"])
            for s in lost
            for r in s.rollouts["home"]
            if r["recoveries"]
        ],
        bool,
    )
    arrived, done, won = draws.T
    out = {
        "lost": {
            "n": len(lost),
            "done": {a: rate(lost, a, stage_done) for a in ("requery", "home")},
            "done_home-requery": diff(lost, outcome=stage_done),
            "success": {a: rate(lost, a) for a in ("requery", "home")},
            "home": {
                "arrived": pct(arrived.mean()),
                "done_if_arrived": pct(done[arrived].mean()),
                "done_if_not_arrived": pct(done[~arrived].mean()),
                "success_if_arrived_and_done": pct(won[arrived & done].mean()),
            },
        }
    }

    def effect(T):
        return {"n": len(T), "done": diff(T, outcome=stage_done), "success": diff(T)}

    out["tap"] = {}
    for family, members in (("groot", GROOT_DISCOVERY), ("other_policies", OTHER_POLICIES)):
        tap = [s for s in S if s.run in members and s.stage_name == TAP]
        out["tap"][family] = {"all": effect(tap), "without_presoakpan": effect([s for s in tap if other(s)])}
        for task in ("PreSoakPan", "RinseSinkBasin", "WashLettuce"):
            T = [s for s in tap if s.task == task]
            out["tap"][family][task] = {
                **effect(T),
                **{f"done_{a}": rate(T, a, stage_done) for a in ("requery", "home")},
                **{f"success_{a}": rate(T, a) for a in ("requery", "home")},
                "success_per_tap_opened_home": pct(
                    sum(s.success("home") for s in T) / sum(s.stage_done("home") for s in T)
                ),
                "steps_left": int(np.median([s.horizon - s.alarm for s in T])),
                "stages_left": T[0].stages_left,
            }
    P = [s for s in S if groot(s) and presoak(s)]
    out["presoakpan_by_stage"] = {
        n: effect([s for s in P if s.stage_name == n]) for n in sorted({s.stage_name for s in P if s.stage_name})
    }
    out["presoakpan_tap_by_run"] = {
        r: effect([s for s in P if s.run == r and s.stage_name == TAP]) for r in GROOT_DISCOVERY
    }
    return out


def robustness(S) -> dict:
    """Weights, clusters, arrival of the return, first run against its repetition."""
    false = [s for s in S if s.group == "false_alarm"]
    gain, scene = [s.success("home") - s.success("requery") for s in S], [s.scene for s in S]

    def kitchens(T):
        return cluster_t([s.success("home") - s.success("requery") for s in T], [s.kitchen for s in T])

    first, fresh = ([s for s in S if s.run == r] for r in ("gr00t_full", "gr00t_full_fresh"))
    return {
        "equal_weight_per_task": equal_weight(gain, [s.task for s in S], scene),
        "equal_weight_per_run": equal_weight(gain, [s.run for s in S], scene),
        "without_run": {
            r: diff([s for s in S if s.run != r])
            for r in ("gr00t_full_heldout", "gr00t_full_heldout_scene", "gr00t_10p_fresh")
        },
        "clustered_by_kitchen": {
            "all": kitchens(S),
            "without_presoakpan": kitchens([s for s in S if other(s)]),
            "groot_presoakpan": kitchens([s for s in S if groot(s) and presoak(s)]),
            "false_alarm": kitchens(false),
        },
        "return_arrived": diff([s for s in S if s.return_error <= ARRIVED_M]),
        "return_arrived_without_presoakpan": diff([s for s in S if s.return_error <= ARRIVED_M and other(s)]),
        "return_not_arrived": diff([s for s in S if s.return_error > ARRIVED_M]),
        "first_run-fresh": {
            f"home-{b}": bootstrap_difference(*([s.success("home") - s.success(b) for s in T] for T in (first, fresh)))
            for b in ("continue", "requery")
        },
    }


def returns(S) -> dict:
    steps = [s.return_steps for s in S]
    second = {
        a: pct(np.mean([len(r["recoveries"]) > 1 for s in S for r in s.rollouts[a]])) for a in ("home", "requery")
    }
    return {
        "median_steps": int(np.median(steps)),
        "p5_p95_steps": [int(v) for v in np.percentile(steps, [5, 95])],
        "stopped_more_than_10cm_short": pct(np.mean([s.return_error > ARRIVED_M for s in S])),
        "second_intervention": second,
    }


def alarm_coverage(S) -> dict:
    """The gripper alarm on the full-data checkpoint: first run and first held-out run."""
    names, c = ("gr00t_full", "gr00t_full_heldout"), Counter()
    stalled = {(s.run, s.task, s.episode) for s in S}
    for name in names:
        for recs in load_episodes(get_run(name)).values():
            for r in recs:
                kind = "successes" if r["success"] else "failures"
                c[kind] += 1
                c[f"{kind}_with_alarm"] += (name, r["task"], r["episode"]) in stalled
    return {**c, "false_alarm_rate": pct(c["successes_with_alarm"] / c["successes"])}


def repeatability() -> dict:
    """How often a rollout with the seed of the original episode repeats its next 320 steps."""
    out = {}
    for name in AUDIT:
        same = [r for r in load_rollouts(get_run(name)) if r["arm"] == "same_seed" and valid(r)]
        out[name] = {
            "n": len(same),
            "repeated": sum(bool(r["reproduced"]) for r in same),
            "share": pct(np.mean([bool(r["reproduced"]) for r in same])),
        }
    return out


# ----------------------------------------------------------------------------------- side studies


def paired(rollouts, arms, pairs) -> dict:
    """Mean success and paired differences over the episodes that have every arm."""
    table = {k: v for k, v in by_stall(rollouts).items() if all(a in v for a in arms)}
    keys = sorted(table)
    mean = {a: np.array([np.mean([r["success"] for r in table[k][a]]) for k in keys]) for a in arms}
    return {
        "n": len(keys),
        "success": {a: pct(v.mean()) for a, v in mean.items()},
        **{f"{a}-{b}": bootstrap(mean[a] - mean[b], keys) for a, b in pairs},
    }


def timing() -> dict:
    """Going back with perfect timing (Table 1)."""
    rollouts = load_rollouts(get_run("gr00t_full"), "timed")
    arms = list(protocol()["timed"]["arms"])
    pairs = [(a, "stay") for a in arms if a != "stay"] + [
        ("home_placed", "stage_start_placed"),
        ("home_placed", "scene_at_stage_start"),
        ("home_driven", "stage_start_driven"),
    ]
    out = paired(rollouts, arms, pairs)
    # sensitivity: placed poses that overlap the scene count as failures instead of being left out
    out["overlap"] = {
        "excluded": sum(r["excluded"] for r in rollouts),
        "placed": sum(r["arm"].endswith("_placed") for r in rollouts),
        "as_failures": paired([{**r, "excluded": False} for r in rollouts], arms, pairs),
    }
    left = {(r["arm"], r["task"], r["episode"]): r["steps_left"] for r in rollouts}
    keys = [k for k, v in by_stall(rollouts).items() if all(a in v for a in arms)]
    out["steps_left"] = {
        a: round(float(np.mean([left[(a, *k)] for k in keys]))) for a in ("scene_at_stage_start", "stay")
    }
    return out


def first_run_targets() -> dict:
    """The other online recoveries of the first run; and its planned comparison over all 200 episodes,
    where an episode without an alarm keeps its outcome under every arm."""
    others = ("home_jointpath", "last_grip_change", "lookback", "lift", "requery")
    run = get_run("gr00t_full")
    out = paired(load_rollouts(run), ("home", *others), [("home", a) for a in others])
    table = by_stall(load_rollouts(run))
    keys = [(r["task"], r["episode"]) for v in load_episodes(run).values() for r in v]
    gain = [
        np.mean([r["success"] for r in table[k]["home"]]) - np.mean([r["success"] for r in table[k]["requery"]])
        if all(a in table[k] for a in ("home", "requery"))
        else 0.0
        for k in keys
    ]
    out["planned_all_episodes"] = bootstrap(gain, keys)
    return out


def stage_start_online() -> dict:
    """Online return to the pose at the start of the stage, 63 stalls of the fresh-episode run."""
    rollouts = load_rollouts(get_run("gr00t_full_fresh")) + load_rollouts(get_run("gr00t_full_fresh_stage_start"))
    return paired(rollouts, ("stage_start", "home", "requery"), [("stage_start", "requery"), ("stage_start", "home")])


def memory_reset() -> dict:
    """REKI-2B: clearing the memory after the return."""
    return paired(load_rollouts(get_run("reki")), ("home_reset_memory", "home"), [("home_reset_memory", "home")])


def extra_time() -> dict:
    """600 extra steps for the lost stalls of the 10% and 30% checkpoints. `short`: at the alarm
    there was less time than the remaining stages normally take, plus a return."""
    rows = []
    for name in ("gr00t_10p", "gr00t_30p"):
        run, extra = get_run(name), get_run(f"{name}_extra")
        episodes = load_episodes(run)
        median, length = stage_medians(episodes)
        recs = {(r["task"], r["episode"]): r for v in episodes.values() for r in v}
        new = by_stall(load_rollouts(extra))
        for key, arms in by_stall(load_rollouts(run)).items():
            r = recs[key]
            if r["success"] or not all(a in arms for a in ARMS) or any(x["success"] for x in arms["continue"]):
                continue
            alarm = arms["home"][0]["alarm"]
            rest = [median.get((key[0], i)) for i in range(completed_by(r["events"], alarm), r["num_stages"])]
            if key[0] not in length or not rest or None in rest:
                continue
            cost = [x["recoveries"][0]["steps"] for x in arms["home"] if x.get("recoveries")]
            cost = float(np.mean(cost)) if cost else protocol()["analysis"]["return_cost_steps"]
            short = r["horizon"] - alarm - cost - sum(rest) < 0
            needed = ARMS if short else ("continue", "home")  # re-query was run for the short ones only
            if not all(a in new.get(key, {}) for a in needed):
                continue

            def by_step(arm, limit, arms=new[key]):
                return float(np.mean([bool(x["success"]) and x["success_step"] <= limit for x in arms[arm]]))

            rows.append(
                {
                    "short": short,
                    "scene": r["env_seed"],
                    **{(a, e): by_step(a, r["horizon"] + e) for a in needed for e in (0, extra.extra_steps)},
                }
            )
    out = {}
    for name, short in (("short_of_time", True), ("enough_time", False)):
        T = [r for r in rows if r["short"] == short]
        arms = ARMS if short else ("continue", "home")
        out[name] = {
            "n": len(T),
            "success_before_after": {a: [pct(np.mean([r[a, e] for r in T])) for e in (0, 600)] for a in arms},
            **{
                f"home-{b}": bootstrap([r["home", 600] - r[b, 600] for r in T], [r["scene"] for r in T])
                for b in arms
                if b != "home"
            },
        }
    return out


def replay_versions() -> dict:
    """Continue in the first run with the first version of the replay and with the final one."""
    run = get_run("gr00t_full")
    old = [{**r, "arm": "first"} for r in load_rollouts(run, "first_replay") if r["arm"] == "continue"]
    return paired(old + load_rollouts(run), ("first", "continue"), [("first", "continue")])


def example_stalls(S) -> dict:
    """The three stalls of Fig. 5."""
    wanted = (
        ("gr00t_10p_fresh", "PreSoakPan", 51),
        ("gr00t_full_heldout", "LoadDishwasher", 18),
        ("gr00t_full_heldout", "ScrubCuttingBoard", 45),
    )
    return {
        f"{s.task}": {
            "original": s.original_success,
            **{a: [sum(r["success"] for r in s.rollouts[a]), len(s.rollouts[a])] for a in ARMS},
        }
        for w in wanted
        for s in S
        if (s.run, s.task, s.episode) == w
    }


def compute() -> dict:
    S = load_audit()
    return {
        "counts": counts(S),
        "runs": per_run(S),
        "pools": pooled(S),
        "who_gains": who_gains(S),
        "xr1_heldout": xr1_heldout(S),
        "by_arrival": by_arrival(S),
        "by_time_left": by_time_left(S),
        "lost_time": lost_time(S),
        "lost_label": lost_label(S),
        "one_intervention": one_intervention(S),
        "planned_tests": planned_tests(S),
        "stalled_stage": stalled_stage(S),
        "robustness": robustness(S),
        "returns": returns(S),
        "alarm_coverage": alarm_coverage(S),
        "repeatability": repeatability(),
        "timing": timing(),
        "first_run_targets": first_run_targets(),
        "stage_start_online": stage_start_online(),
        "memory_reset": memory_reset(),
        "extra_time": extra_time(),
        "replay_versions": replay_versions(),
        "example_stalls": example_stalls(S),
    }


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    out = compute()
    (RESULTS / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{out['counts']['stalls']} stalls; Home minus Re-query {out['pools']['all']['home-requery']}")
    print(f"wrote {RESULTS / 'results.json'}")


if __name__ == "__main__":
    main()
