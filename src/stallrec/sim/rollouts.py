"""The rollouts themselves: original episodes, the online arms and the arms with perfect timing.
Each function takes one item of stallrec/plans.py and returns its record."""

from __future__ import annotations

import json

import numpy as np

from ..alarms import gripper_events, scene_events, scene_moved
from ..config import Run, get_run, protocol
from ..plans import TIMED
from ..policies.spec import SPECS
from ..records import GRIPPER, load_meta, write_atomic
from ..seeds import call_seed
from .episode import CHECKPOINT_EVERY, Episode, sample_scene
from .motion import lift, place, return_by_joints, return_to
from .replay import Replayer
from .video import Recorder


def closes(action: dict) -> bool:
    return bool(action[GRIPPER][0] > 0.5)


def play(ep: Episode, policy, seed: int, end: int, first_call: int = 0):
    """Let the policy act until the task is solved or step `end`; yields (action, won) per step."""
    call = first_call
    while ep.t < end:
        chunk = policy.chunk(ep.policy_obs(), call_seed(seed, call))
        call += 1
        for action in chunk:
            won = ep.step(action)
            yield action, won
            if won or ep.t >= end:
                return


# --------------------------------------------------------------------------- original episodes


def run_original(run: Run, task: str, spec: dict, horizon: int, policy, video: Recorder) -> dict:
    """An episode without any intervention. Stores its actions, the simulator state every 10 steps
    and at every completed stage, and the scene, so that it can be replayed exactly."""
    e = spec["episode"]
    if run.scenes_of:
        meta = load_meta(get_run(run.scenes_of), task, e) if _has_scene(run, task, e) else None
    else:
        meta = None
    if meta is None:
        meta = sample_scene(task, spec["env_seed"], spec.get("reference_state_hash"))
    ep = Episode(task, meta, spec["env_seed"], SPECS[run.policy])
    policy.begin(f"original:{task}:{e}")
    actions, states = [], {0: ep.state()}
    stages, won = ep.tracker.completed_count, False
    video(ep)
    for action, won in play(ep, policy, spec["policy_seed"], horizon):  # noqa: B007
        actions.append(action)
        if ep.t % CHECKPOINT_EVERY == 0 or ep.tracker.completed_count > stages:
            states[ep.t] = ep.state()
        stages = ep.tracker.completed_count
        video(ep)
    summary = ep.tracker.summary(success=won, episode_steps=ep.t)
    folder, stem = run.episodes_dir / task, f"{e:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    keys = sorted(actions[0])
    with open(folder / f"{stem}.npz.tmp", "wb") as fh:
        np.savez_compressed(
            fh,
            ckpt_t=np.array(list(states)),
            qpos=np.array([q for q, _ in states.values()]),
            qvel=np.array([v for _, v in states.values()]),
            act_keys=np.array(keys),
            **{f"act{i}": np.array([a[k] for a in actions]) for i, k in enumerate(keys)},
        )
    (folder / f"{stem}.npz.tmp").replace(folder / f"{stem}.npz")
    write_atomic(folder / f"{stem}.meta.json", json.dumps(meta))
    rec = {
        "task": task,
        "episode": e,
        "env_seed": spec["env_seed"],
        "policy_seed": spec["policy_seed"],
        "horizon": horizon,
        "success": bool(won),
        "success_step": ep.success_step,
        "steps": ep.t,
        "num_stages": summary["num_stages"],
        "events": summary["stage_events"],
        "state_hash": ep.hash,
    }
    ep.close()
    write_atomic(folder / f"{stem}.json", json.dumps(rec))  # last: marks the episode as done
    return rec


def _has_scene(run: Run, task: str, episode: int) -> bool:
    return (get_run(run.scenes_of).episodes_dir / task / f"{episode:03d}.meta.json").exists()


# --------------------------------------------------------------------------------- online arms


class Watch:
    """The alarm while a recovery rollout runs. Starts from the history of the original episode;
    the clock restarts at every event and after every recovery."""

    def __init__(self, run: Run, item: dict, meta: dict, trace: dict):
        self.scene, self.threshold = run.alarm == "scene", item["threshold"]
        start = item["start"]
        #: configurations the robot can go back to: every 10 steps while the policy acts
        self.history = {t: q for t, (q, _) in trace["states"].items() if t <= start and t % CHECKPOINT_EVERY == 0}
        #: the same, plus the steps at which a stage was completed
        self.stage_history = {t: q for t, (q, _) in trace["states"].items() if t <= start}
        changes = gripper_events(trace["gripper"][:start])
        self.last_grip_change = int(changes[-1]) if len(changes) else 0
        self.clock = self.last_grip_change
        self.closed = closes(trace["actions"][start - 1])
        if self.scene:
            self.n_objects = len(meta["object_cfgs"])
            steps = sorted(self.history)
            events = scene_events(steps, [self.history[t] for t in steps], self.n_objects)
            self.clock = int(events[-1]) if events.size else 0
            self.before = np.array(self.history[steps[-1]])
        self.stages = 0  # set by restart(), which follows the first recovery

    def step(self, ep: Episode, action: dict) -> bool:
        """After a step of the policy: record it; True if the alarm sounds."""
        if ep.tracker.completed_count > self.stages:
            self.stage_history[ep.t] = ep.state()[0]
        self.stages = ep.tracker.completed_count
        if closes(action) != self.closed:
            self.closed = not self.closed
            self.last_grip_change = ep.t
            if not self.scene:
                self.clock = ep.t
        if ep.t % CHECKPOINT_EVERY == 0:
            q = self.history[ep.t] = ep.state()[0]
            if self.scene:
                if scene_moved(self.before, q, self.n_objects):
                    self.clock = ep.t
                self.before = q
        return ep.t - self.clock > self.threshold

    def restart(self, ep: Episode) -> None:
        self.clock = self.last_grip_change = ep.t
        self.stages = ep.tracker.completed_count
        if self.scene:
            self.before = ep.state()[0]

    def target(self, arm: str, ep: Episode) -> np.ndarray:
        """The stored configuration an arm returns to."""
        if arm == "stage_start":
            done = [
                int(e["completed_step"])
                for e in ep.stage_events()
                if e.get("completed_step") is not None and e["completed_step"] <= ep.t
            ]
            history, want = self.stage_history, max(done, default=0)
        else:
            history = self.history
            want = {
                "lookback": max(0, ep.t - protocol()["recovery"]["lookback_steps"]),
                "last_grip_change": self.last_grip_change,
            }.get(arm, 0)
        return history[max(t for t in history if t <= want)]


def run_recovery(run: Run, item: dict, policy, replayer: Replayer, video: Recorder) -> dict:
    """Replay to the alarm, recover, let the policy go on; if the alarm sounds again, recover once
    more. For the arm requery the recovery is nothing but the new query."""
    rec, meta, trace = replayer.load(item["task"], item["episode"])
    out = {**item, "success": False, "replay_ok": False, "excluded": False, "recoveries": []}
    ep = replayer.reset(rec, meta, trace)
    if ep is None:
        return out
    end = ep.limit = rec["horizon"] + run.extra_steps
    stream = f"{item['arm']}:{item['task']}:{item['episode']}:{item['j']}"
    policy.begin(stream)
    ok, worst = replayer.replay(ep, trace, item["start"], policy, rec["policy_seed"])
    out.update(replay_ok=ok, replay_max_diff=worst)
    if not ok:
        return out
    if run.extra_steps:
        ep.extend(end)
    watch, action = Watch(run, item, meta, trace), trace["actions"][item["start"] - 1]
    cfg, arm = protocol(), item["arm"]
    won, call = False, 0

    def recover() -> bool:
        info, solved = {"t": ep.t}, False
        if arm == "lift":
            solved = lift(ep, action, cfg["lift"])
        elif arm != "requery":
            move = return_by_joints if arm == "home_jointpath" else return_to
            info.update(move(ep, watch.target(arm, ep), action, cfg["return"]))
            solved = info["won_during"]
            if arm == "home_reset_memory":
                policy.begin(stream)
        info["t_end"] = ep.t
        out["recoveries"].append(info)
        watch.restart(ep)
        return solved

    won = recover()
    while not won and ep.t < end:
        chunk = policy.chunk(ep.policy_obs(), call_seed(item["policy_seed"], call))
        call += 1
        for action in chunk:
            won = ep.step(action)
            alarm = watch.step(ep, action)
            video(ep)
            if won or ep.t >= end:
                break
            if alarm and len(out["recoveries"]) < cfg["recovery"]["max_per_rollout"]:
                won = recover()
                break
    return _finish(run, rec, ep, won, out)


def run_continue(run: Run, item: dict, policy, replayer: Replayer, video: Recorder) -> dict:
    """Replay to the first scheduled query after the alarm and let the policy go on, with fresh noise
    (continue) or with the seed and call index of the original episode (same_seed). same_seed only
    asks whether the simulator repeats the original episode: it stops once 320 steps agree."""
    rec, meta, trace = replayer.load(item["task"], item["episode"])
    out = {**item, "success": False, "replay_ok": False, "excluded": False}
    ep = replayer.reset(rec, meta, trace)
    if ep is None:
        return out
    policy.begin(f"{item['arm']}:{item['task']}:{item['episode']}:{item['j']}")
    ok, worst = replayer.replay(ep, trace, item["start"], policy, rec["policy_seed"])
    out.update(replay_ok=ok, replay_max_diff=worst)
    if not ok:
        return out
    end = rec["horizon"] + run.extra_steps
    if run.extra_steps:
        ep.extend(end)
    cfg, same = protocol()["same_seed"], item["arm"] == "same_seed"
    won, gaps = False, []
    for action, won in play(ep, policy, item["policy_seed"], end, item["first_call"]):  # noqa: B007
        if ep.t <= len(trace["actions"]):
            before = trace["actions"][ep.t - 1]
            gaps.append(
                max(float(np.abs(np.asarray(action[k], float) - np.asarray(before[k], float)).max()) for k in before)
            )
        video(ep)
        checked = ep.t - item["start"] >= cfg["check_steps"] and (ep.t - item["start"]) % SPECS[run.policy].chunk == 0
        if same and not won and ep.t < end and checked and max(gaps) <= cfg["action_tol"]:
            out.update(
                success=rec["success"],
                success_step=rec["success_step"],
                end_step=ep.t,
                completed_stages=ep.tracker.completed_count,
                stopped_early=True,
                reproduced=True,
                n_compared=len(gaps),
            )
            return out
    if same:
        out.update(stopped_early=False, reproduced=max(gaps) <= cfg["action_tol"], n_compared=len(gaps))
    return _finish(run, rec, ep, won, out)


def _finish(run: Run, rec: dict, ep: Episode, won: bool, out: dict) -> dict:
    out.update(
        success=bool(won), success_step=ep.success_step, end_step=ep.t, completed_stages=ep.tracker.completed_count
    )
    if "recoveries" in out:
        out["n_recoveries"] = len(out["recoveries"])
    if run.extra_steps:
        out.update(horizon=rec["horizon"], extra_steps=run.extra_steps, stage_events=ep.stage_events())
    return out


# --------------------------------------------------------------------------- arms with perfect timing


def timed_target(where: str, item: dict, gripper: np.ndarray) -> int:
    """Stored step whose robot configuration a timed arm goes to."""
    if where == "stage_start":
        return item["stage_start"]
    if where == "home":
        return 0
    if where == "lookback":
        t = max(0, item["start"] - protocol()["recovery"]["lookback_steps"])
    else:  # grip_change
        changes = gripper_events(gripper[: item["start"]])
        t = int(changes[-1]) if len(changes) else 0
    return t // CHECKPOINT_EVERY * CHECKPOINT_EVERY


def run_timed(run: Run, item: dict, policy, replayer: Replayer, video: Recorder) -> dict:
    rec, meta, trace = replayer.load(item["task"], item["episode"])
    out = {**item, "success": False, "replay_ok": False, "excluded": False}
    ep = replayer.reset(rec, meta, trace)
    if ep is None:
        return out
    ep.limit = rec["horizon"]
    policy.begin(f"timed:{item['arm']}:{item['task']}:{item['episode']}:{item['j']}")
    ok, worst = replayer.replay(ep, trace, item["start"])
    out.update(replay_ok=ok, replay_max_diff=worst)
    if not ok:
        return out
    cfg, (where, how), won = protocol(), TIMED[item["arm"]], False
    last_action = trace["actions"][item["start"] - 1]
    if where:
        out["target_step"] = timed_target(where, item, trace["gripper"])
        target = trace["states"][out["target_step"]][0]
    if how == "placed":
        out["penetration"] = place(ep, target)
        if out["penetration"] > cfg["timed"]["max_penetration_m"]:
            out["excluded"] = True
            return out
    elif how == "lift":
        won = lift(ep, last_action, cfg["lift"])
    elif how:
        move = return_by_joints if how == "jointpath" else return_to
        out["return"] = move(ep, target, last_action, cfg["return"])
        won = out["return"]["won_during"]
    if not won:
        for _, won in play(ep, policy, item["policy_seed"], rec["horizon"]):  # noqa: B007
            video(ep)
    return _finish(run, rec, ep, won, out)
