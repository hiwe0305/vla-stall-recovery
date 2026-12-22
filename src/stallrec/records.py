"""Reading and writing the stored records (format: data/README.md)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import Run

GRIPPER = "action.gripper_close"


def read_json(path: Path):
    return json.loads(path.read_text())


def write_atomic(path: Path, text: str) -> None:
    """Write to a temporary name first, so that a killed worker leaves no half-written record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def load_episodes(run: Run, tasks: tuple[str, ...] | None = None) -> dict[str, list[dict]]:
    """task -> original episodes, in episode order; the tasks in alphabetical order."""
    out = {}
    for task in sorted(tasks or run.tasks):
        files = sorted((run.episodes_dir / task).glob("[0-9][0-9][0-9].json"))
        if files:
            out[task] = [read_json(f) for f in files]
    return out


def load_meta(run: Run, task: str, episode: int) -> dict:
    """RoboCasa's description of the scene (kitchen layout and style, objects, language)."""
    return read_json(run.episodes_dir / task / f"{episode:03d}.meta.json")


def load_trace(run: Run, task: str, episode: int) -> dict:
    """The recorded actions and the simulator states of an original episode.

    actions: list of action dicts, one per step; states: step -> (qpos, qvel), every 10 steps and
    at every completed stage; gripper: the gripper command of every action (True = close)."""
    with np.load(run.episodes_dir / task / f"{episode:03d}.npz") as z:
        keys = [str(k) for k in z["act_keys"]]
        acts = [z[f"act{i}"] for i in range(len(keys))]
        states = {int(t): (q, v) for t, q, v in zip(z["ckpt_t"], z["qpos"], z["qvel"])}
    actions = [{k: a[t] for k, a in zip(keys, acts)} for t in range(len(acts[0]))]
    return {"actions": actions, "states": states, "gripper": acts[keys.index(GRIPPER)][:, 0] > 0.5}


def load_rollouts(run: Run, study: str = "rollouts") -> list[dict]:
    """Every stored rollout of a run. study: rollouts (online), timed (perfect timing) or
    first_replay (the first version of the replay, see data/README.md)."""
    return [read_json(f) for f in sorted((run.dir / study).glob("*/*.json"))]


def valid(rollout: dict) -> bool:
    """The replay reached the stored state exactly and the rollout was not excluded."""
    return bool(rollout.get("replay_ok")) and not rollout.get("excluded")
