"""The two stall alarms: nothing has happened for an unusually long time.

  gripper   the gripper command has not changed (needs only the policy's own output)
  scene     no object or fixture has moved (reads the simulator state)

"Unusually long" is the 95th percentile, over the successful episodes of the task, of the longest
stretch without an event. It is cross-fitted: the threshold of an episode comes from the other
folds."""

from __future__ import annotations

import numpy as np

from .config import Run, protocol
from .records import load_episodes, load_meta, load_trace

ROBOT_DIMS = 13  # joints of the robot at the front of qpos: base (3), torso (1), arm (7), fingers (2)


def gripper_events(gripper: np.ndarray) -> np.ndarray:
    """Steps at which the gripper command changes."""
    return np.flatnonzero(gripper[1:] != gripper[:-1]) + 1


def scene_moved(q0: np.ndarray, q1: np.ndarray, n_objects: int) -> bool:
    """Whether the scene changed between two states. qpos holds the robot, then the fixtures'
    joints, then a free joint (position and unit quaternion) for each object."""
    tol = protocol()["alarm"]["scene"]
    if n_objects:
        a = q0[-7 * n_objects :].reshape(n_objects, 7)
        b = q1[-7 * n_objects :].reshape(n_objects, 7)
        if (np.linalg.norm(b[:, :3] - a[:, :3], axis=1) > tol["position_m"]).any():
            return True
        dot = np.clip(np.abs(np.sum(a[:, 3:] * b[:, 3:], axis=1)), 0.0, 1.0)
        if (2 * np.arccos(dot) > tol["rotation_rad"]).any():
            return True
    fixtures = slice(ROBOT_DIMS, q0.size - 7 * n_objects)
    return bool((np.abs(q1[fixtures] - q0[fixtures]) > tol["joint"]).any())


def scene_events(steps, qpos, n_objects: int) -> np.ndarray:
    """Checkpoints at which the scene had changed since the previous one."""
    return np.array(
        [int(steps[i]) for i in range(1, len(steps)) if scene_moved(qpos[i - 1], qpos[i], n_objects)], dtype=int
    )


def longest_gap(events: np.ndarray, end: int) -> int:
    """Longest stretch without an event in [0, end]; the start counts as one."""
    points = np.concatenate([[0], events[events < end], [end]])
    return int(np.diff(points).max())


def first_alarm(events: np.ndarray, threshold: float, end: int) -> int | None:
    """First step <= end that is more than `threshold` steps after the last event."""
    points = np.concatenate([[0], events[events < end]])
    for a, b in zip(points, np.concatenate([points[1:], [end]])):
        if b - a > threshold:
            return int(a + np.floor(threshold) + 1)
    return None


def _events(run: Run, rec: dict) -> np.ndarray:
    trace = load_trace(run, rec["task"], rec["episode"])
    if run.alarm == "gripper":
        return gripper_events(trace["gripper"])
    steps = sorted(trace["states"])
    n = len(load_meta(run, rec["task"], rec["episode"])["object_cfgs"])
    return scene_events(steps, [trace["states"][t][0] for t in steps], n)


def alarms(run: Run) -> dict[tuple[str, int], dict]:
    """(task, episode) -> {"threshold": steps, "alarm": first alarm or None}."""
    cfg = protocol()["alarm"]
    episodes = load_episodes(run, run.tasks + run.alarm_tasks)
    rng = np.random.default_rng(0)
    out = {}
    for task, recs in episodes.items():
        fold = rng.permutation(len(recs)) % cfg["folds"]
        if task not in run.tasks:
            continue
        events = [_events(run, r) for r in recs]
        for f in range(cfg["folds"]):
            gaps = [longest_gap(e, r["success_step"]) for e, r, k in zip(events, recs, fold) if k != f and r["success"]]
            threshold = float(np.quantile(gaps, cfg["quantile"])) if gaps else float("inf")
            for e, r, k in zip(events, recs, fold):
                if k == f:
                    end = r["success_step"] if r["success"] else r["horizon"] - cfg["min_steps_left"]
                    out[task, r["episode"]] = {"threshold": threshold, "alarm": first_alarm(e, threshold, end)}
    return out
