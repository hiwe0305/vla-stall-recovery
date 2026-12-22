"""The logic of the rollouts, on the fake simulator (fake_sim.py)."""

import hashlib
import json

import fake_sim
import numpy as np
import pytest

from stallrec.config import ROOT, Run, protocol
from stallrec.plans import CONTINUING, online_items, timed_items
from stallrec.policies.spec import SPECS
from stallrec.records import load_episodes, load_trace

EPISODES, HORIZON = 12, 600
ARMS = {
    "continue": 2,
    "requery": 2,
    "home": 2,
    "home_jointpath": 1,
    "last_grip_change": 1,
    "lookback": 1,
    "lift": 1,
    "stage_start": 1,
    "same_seed": 1,
}


def collect(policy="gr00t", alarm="gripper", episodes=EPISODES, arms=ARMS, **settings):
    """(run, original episodes, items, rollouts) of a small run."""
    from stallrec.sim.replay import Replayer
    from stallrec.sim.rollouts import run_continue, run_original, run_recovery
    from stallrec.sim.video import Recorder

    if SPECS[policy].stateful and arms is ARMS:
        arms = {**ARMS, "home_reset_memory": 1}
    run = Run("t", "", policy, "", "", ("T",), episodes, alarm, arms, **settings)

    def new_policy():
        return fake_sim.Policy(SPECS[policy].chunk, SPECS[policy].stateful)

    for e in range(episodes):
        seeds = {"episode": e, "env_seed": 100 + e, "policy_seed": 7 * e + 1}
        run_original(run, "T", seeds, HORIZON, new_policy(), Recorder(False))
    items, replayer = online_items(run), Replayer(run)
    out = [
        (run_continue if i["arm"] in CONTINUING else run_recovery)(run, i, new_policy(), replayer, Recorder(False))
        for i in items
    ]
    return run, load_episodes(run)["T"], items, out


def test_replay_is_exact(simulator):
    from stallrec.sim.replay import Replayer

    run, recs, _, _ = collect()
    replayer = Replayer(run)
    rec, meta, trace = replayer.load("T", 3)
    ep = replayer.reset(rec, meta, trace)
    ok, worst = replayer.replay(ep, trace, rec["steps"])
    assert ok and worst == 0.0 and ep.t == rec["steps"] and (ep.success_step is not None) == rec["success"]


def test_a_changed_action_is_noticed(simulator):
    from stallrec.sim.replay import Replayer

    run, *_ = collect()
    replayer = Replayer(run)
    rec, meta, trace = replayer.load("T", 3)
    trace["actions"][5] = {k: v + 0.1 for k, v in trace["actions"][5].items()}
    ok, worst = replayer.replay(replayer.reset(rec, meta, trace), trace, 100)
    assert not ok and worst > 0


@pytest.mark.parametrize("policy", list(SPECS))
def test_same_seed_repeats_the_original_episode(simulator, policy):
    """Also for a policy with a memory (REKI-2B) or an observation window (XR-1)."""
    *_, out = collect(policy, "scene", episodes=24, arms={"same_seed": 1})
    assert out and all(r["replay_ok"] and r["reproduced"] for r in out)


def test_arms(simulator):
    run, recs, items, out = collect()
    chunk = SPECS["gr00t"].chunk
    assert {i["arm"] for i in items} == set(ARMS)
    for item, r in zip(items, out):
        assert r["replay_ok"] and r["end_step"] <= HORIZON
        if item["arm"] in CONTINUING:
            assert item["start"] % chunk == 0 and 0 <= item["start"] - item["alarm"] < chunk
            continue
        assert item["start"] == item["alarm"] and 1 <= len(r["recoveries"]) <= protocol()["recovery"]["max_per_rollout"]
        assert r["recoveries"][0]["t"] == item["alarm"]


def test_arms_share_their_seeds(simulator):
    """Rollout j of every arm uses the same seed, so the arms are paired."""
    _, _, items, _ = collect()
    seeds = {}
    for i in items:
        if i["arm"] != "same_seed":
            seeds.setdefault((i["episode"], i["j"]), set()).add(i["policy_seed"])
    assert all(len(s) == 1 for s in seeds.values()) and len({min(s) for s in seeds.values()}) == len(seeds)


def test_home_returns_to_the_start_pose(simulator):
    from stallrec.sim import motion
    from stallrec.sim.replay import Replayer

    run, _, items, _ = collect()
    item = next(i for i in items if i["arm"] == "home")
    replayer = Replayer(run)
    rec, meta, trace = replayer.load("T", item["episode"])
    ep = replayer.reset(rec, meta, trace)
    replayer.replay(ep, trace, item["start"])
    q0, before = trace["states"][0][0], np.abs(ep.state()[0][:11] - trace["states"][0][0][:11]).max()
    held = trace["actions"][item["start"] - 1]
    motion.return_to(ep, q0, held, protocol()["return"])
    assert np.abs(ep.state()[0][:11] - q0[:11]).max() < 0.5 * before


def test_extra_steps(simulator):
    _, _, _, short = collect()
    _, _, items, long = collect(extra_steps=300)
    assert max(r["end_step"] for r in short) == HORIZON and max(r["end_step"] for r in long) == HORIZON + 300
    assert all(b["success"] for a, b in zip(short, long) if a["success"])


def test_perfect_timing(simulator, monkeypatch):
    from stallrec.sim.replay import Replayer
    from stallrec.sim.rollouts import run_timed
    from stallrec.sim.video import Recorder

    run, *_ = collect()
    monkeypatch.setitem(protocol()["timed"], "stall_factor", 0.6)
    monkeypatch.setitem(protocol()["timed"], "stall_min_steps", 20)
    items, replayer = timed_items(run), Replayer(run)
    done = {}
    for item in items:
        r = run_timed(run, item, fake_sim.Policy(16, stateful=False), replayer, Recorder(False))
        done.setdefault(item["arm"], []).append(r)
        assert r["replay_ok"] and (r["excluded"] or r["end_step"] <= HORIZON)
        if item["arm"].endswith("_placed"):
            assert r["excluded"] == (r["penetration"] > protocol()["timed"]["max_penetration_m"])
        if item["arm"] == "scene_at_stage_start":
            assert item["start"] == item["stage_start"]
    assert {*protocol()["timed"]["arms"], "control"} == set(done)


def test_film_logs_every_state(simulator):
    from stallrec.sim.film import FilmedEpisode, FilmingReplayer

    run, recs, _, _ = collect()
    rec = recs[2]
    replayer = FilmingReplayer(run, episode_class=FilmedEpisode)
    _, meta, trace = replayer.load("T", 2)
    ep = replayer.reset(rec, meta, trace)
    replayer.replay(ep, trace, rec["steps"])
    assert len(ep.log["qpos"]) == rec["steps"] + 1 and ep.log["rgba_t"] == [0]
    assert np.array_equal(ep.log["qpos"][10], trace["states"][10][0])
    assert ep.log["grip"][1:] == load_trace(run, "T", 2)["gripper"].astype(float).tolist()


def outcome(r: dict) -> list:
    returns = [[x["t"], x.get("steps"), round(x.get("pos_err_m") or 0, 4)] for x in r.get("recoveries") or []]
    return [r["arm"], r["episode"], r["j"], r["success"], r["end_step"], r["completed_stages"], returns]


@pytest.mark.parametrize(
    "policy, alarm, extra", [(p, "gripper", 0) for p in SPECS] + [("gr00t", "scene", 0), ("gr00t", "gripper", 300)]
)
def test_unchanged(simulator, policy, alarm, extra):
    """The outcomes of a small run on the fake simulator stay what they were when this code was
    compared, record by record, with the code that collected the data of the paper."""
    _, _, _, out = collect(policy, alarm, extra_steps=extra)
    text = json.dumps([outcome(r) for r in out])
    found = f"{len(out)} {hashlib.sha256(text.encode()).hexdigest()[:16]}"
    golden = json.loads((ROOT / "tests/golden.json").read_text())
    assert found == golden[f"{policy} {alarm} {extra}"]
