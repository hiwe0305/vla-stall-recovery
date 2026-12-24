"""The settings the code reads are the ones declared in the dated plans."""

import pytest

from stallrec.analysis.statistics import reading
from stallrec.config import AUDIT, CONFIGS, TABLE_ORDER, protocol, runs, tomllib
from stallrec.policies.spec import SPECS
from stallrec.records import read_json


def plan(name: str) -> dict:
    return tomllib.loads((CONFIGS / "plans" / f"{name}.toml").read_text())


def test_alarm_and_recovery():
    online, p = plan("03_online_first_run")["r3"], protocol()
    assert p["alarm"]["quantile"] == online["trigger_quantile"]
    assert p["recovery"] == {"max_per_rollout": online["k_max"], "lookback_steps": online["lookback"]}
    same = plan("05_continue_arm_and_replay")["audit"]
    assert p["same_seed"] == {"check_steps": same["check_steps"], "action_tol": same["repro_tol"]}


def test_return_motion():
    declared, p = plan("02_return_targets")["r2"], protocol()
    for key, value in p["return"].items():
        assert declared[key] == value, key
    assert p["lift"] == {
        "steps": declared["lift_steps"],
        "z": declared["lift_z"],
        "settle_steps": declared["settle_steps"],
    }


def test_perfect_timing():
    first, second, p = plan("01_perfect_timing")["c4"], plan("02_return_targets")["r2"], protocol()["timed"]
    assert p["stall_factor"] == first["stall_factor"] and p["stall_min_steps"] == first["stall_min_steps"]
    assert p["max_penetration_m"] == first["max_penetration"] and p["controls_per_task"] == first["controls_per_task"]
    arms = p["arms"]
    assert arms["stay"] == arms["scene_at_stage_start"] == arms["stage_start_placed"] == first["group_size"]
    names = {
        "H": "home_placed",
        "L": "lookback_placed",
        "G": "grip_change_placed",
        "Z": "lift",
        "Hc": "home_driven",
        "Bc": "stage_start_driven",
        "Hj": "home_jointpath",
    }
    assert {names[k]: n for k, n in second["group_size"].items()} == {names[k]: arms[names[k]] for k in names}


@pytest.mark.parametrize(
    "run, name, episodes",
    [
        ("gr00t_full_heldout", "06_heldout_tasks", 100),
        ("gr00t_full_fresh", "07_fresh_episodes", 115),
        ("pi05", "08_pi05", 50),
        ("reki", "09_reki", 75),
        ("xr1", "10_xr1", 100),
        ("gr00t_full_heldout_scene", "11_scene_alarm", 100),
        ("xr1_heldout", "17_xr1_heldout", 100),
        ("gr00t_30p", "13_less_data", 50),
        ("gr00t_10p", "13_less_data", 50),
        ("gr00t_10p_fresh", "14_less_data_fresh", 60),
    ],
)
def test_runs(run, name, episodes):
    declared, r = plan(name)["s2"], runs()[run]
    assert r.episodes == declared["episodes_per_task"] == episodes
    assert r.arms["continue"] == declared["placebo_group_size"]
    assert (r.arms["home"], r.arms["requery"]) == (
        declared["r3_group_sizes"]["home"],
        declared["r3_group_sizes"]["reseed"],
    )
    assert protocol()["analysis"]["margin_pp"] == 100 * declared["equivalence_margin"]
    assert SPECS[r.policy].chunk == declared.get("chunk", 16)


def test_run_table_is_consistent():
    assert sorted(AUDIT) == sorted(TABLE_ORDER)
    for run in runs().values():
        seeds = read_json(CONFIGS / "seeds" / run.seeds)["tasks"]
        assert all(len(seeds[t]["episodes"]) >= run.episodes for t in run.tasks), run.name
        for other in (run.episodes_of, run.scenes_of):
            assert other is None or set(run.tasks) <= set(runs()[other].tasks)
        if run.items:
            assert (CONFIGS / "items" / run.items).exists()


@pytest.mark.parametrize(
    "est, low, high, expected",
    [
        (6, 1, 11, "benefit"),
        (4, 1, 7, "inconclusive"),
        (-6, -11, -1, "harm"),
        (1, -3, 4.9, "equivalent"),
        (1, -3, 5.0, "inconclusive"),
        (6, -1, 13, "inconclusive"),
    ],
)
def test_decision_rule(est, low, high, expected):
    assert reading({"est": est, "ci90": [low, high]}, 5) == expected
