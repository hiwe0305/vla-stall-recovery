"""The stored records as tables (Parquet), for the published data set. Columns: data/README.md.

The records themselves stay as they are (`raw/` of the data set); the tables hold the same values with
one fixed schema, `valid` and `exclusion_reason` for every rollout, and no outcome where there is none."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from .config import Run
from .records import read_json

INT, FLOAT, TEXT, BOOL = pa.int64(), pa.float64(), pa.string(), pa.bool_()
STAGES = pa.list_(
    pa.struct({"stage_idx": INT, "stage_name": TEXT, "atomic_skill": TEXT, "entered_step": INT, "completed_step": INT})
)
RETURN = {
    "base_err0_m": FLOAT,
    "base_steps": INT,
    "base_err_m": FLOAT,
    "steps": INT,
    "pos_err_m": FLOAT,
    "rot_err": FLOAT,
    "arm_q_err": FLOAT,
    "won_during": BOOL,
    "n_waypoints": INT,
}
WHERE = {"run": TEXT, "policy": TEXT, "task": TEXT, "task_set": TEXT, "episode": INT}
OUTCOME = {
    "success": BOOL,
    "success_step": INT,
    "end_step": INT,
    "completed_stages": INT,
    "valid": BOOL,
    "exclusion_reason": TEXT,
    "replay_ok": BOOL,
    "replay_max_diff": FLOAT,
}

EPISODES = pa.schema(
    {
        **WHERE,
        "env_seed": INT,
        "policy_seed": INT,
        "horizon": INT,
        "success": BOOL,
        "success_step": INT,
        "steps": INT,
        "num_stages": INT,
        "events": STAGES,
        "layout_id": INT,
        "style_id": INT,
        "instruction": TEXT,
        "scene_json": TEXT,
        "state_hash": TEXT,
    }
)
ROLLOUTS = pa.schema(
    {
        **WHERE,
        "env_seed": INT,
        "study": TEXT,
        "arm": TEXT,
        "j": INT,
        "policy_seed": INT,
        "alarm_type": TEXT,
        "alarm": INT,
        "threshold": FLOAT,
        "start": INT,
        "horizon": INT,
        "extra_steps": INT,
        "original_success": BOOL,
        **OUTCOME,
        "n_recoveries": INT,
        "recoveries": pa.list_(pa.struct({"t": INT, "t_target": INT, **RETURN, "memory_reset": BOOL, "t_end": INT})),
        "stage_events": STAGES,
        "first_call": INT,
        "stopped_early": BOOL,
        "reproduced": BOOL,
        "n_compared": INT,
        "first_chunk_max_diff": FLOAT,
        "first_step_over_tol": INT,
        "error": TEXT,
    }
)
TIMED = pa.schema(
    {
        **WHERE,
        "env_seed": INT,
        "arm": TEXT,
        "j": INT,
        "policy_seed": INT,
        "stage": INT,
        "stage_start": INT,
        "start": INT,
        "steps_left": INT,
        "horizon": INT,
        "original_success": BOOL,
        "target_step": INT,
        "penetration": FLOAT,
        **OUTCOME,
        "return": pa.struct({**RETURN, "penetration_end": FLOAT, "objects_qpos_change": FLOAT}),
    }
)
ACTIONS = {
    "action.base_motion": pa.list_(pa.list_(pa.float32())),
    "action.control_mode": pa.list_(pa.float32()),
    "action.end_effector_position": pa.list_(pa.list_(pa.float32())),
    "action.end_effector_rotation": pa.list_(pa.list_(pa.float32())),
    "action.gripper_close": pa.list_(pa.float32()),
}
TRAJECTORIES = pa.schema(
    {
        **WHERE,
        "steps": INT,
        **ACTIONS,
        "state_step": pa.list_(INT),
        "qpos": pa.list_(pa.list_(FLOAT)),
        "qvel": pa.list_(pa.list_(FLOAT)),
    }
)


def _table(rows: list[dict], schema: pa.Schema) -> pa.Table:
    """Refuses a field that the schema does not know, so that nothing is lost silently."""

    def check(value, kind, name):
        if pa.types.is_struct(kind) and value is not None:
            unknown = set(value) - {f.name for f in kind}
            assert not unknown, f"{name}: {unknown}"
        elif pa.types.is_list(kind) and pa.types.is_struct(kind.value_type):
            for v in value or ():
                check(v, kind.value_type, name)

    for row in rows:
        assert not set(row) - set(schema.names), set(row) - set(schema.names)
        for f in schema:
            check(row.get(f.name), f.type, f.name)
    return pa.Table.from_pylist(rows, schema)


def _where(run: Run, task: str) -> dict:
    held_out = run.name.startswith("gr00t_full_heldout")
    kind = "screening" if task in run.alarm_tasks else "held_out" if held_out else "discovery"
    return {"run": run.name, "policy": run.policy, "task": task, "task_set": kind}


def _episode_files(run: Run) -> list[Path]:
    return sorted(run.episodes_dir.glob("*/[0-9][0-9][0-9].json"))


def episodes(run: Run) -> pa.Table:
    rows = []
    for f in _episode_files(run):
        r, text = read_json(f), f.with_suffix(".meta.json").read_text()
        scene = json.loads(text)
        rows.append(
            {
                **_where(run, r["task"]),
                **r,
                "layout_id": scene["layout_id"],
                "style_id": scene["style_id"],
                "instruction": scene["lang"],
                "scene_json": text,
            }
        )
    return _table(rows, EPISODES)


def trajectory(run: Run, file: Path) -> pa.Table:
    """One row: all actions of an episode, and its simulator states (every 10 steps)."""
    r = read_json(file)
    with np.load(file.with_suffix(".npz")) as z:
        keys = [str(k) for k in z["act_keys"]]
        assert set(keys) == set(ACTIONS), keys
        acts = {k: z[f"act{i}"] for i, k in enumerate(keys)}
        row = {
            **_where(run, r["task"]),
            "episode": r["episode"],
            "steps": len(acts[keys[0]]),
            **{k: (a[:, 0] if pa.types.is_floating(ACTIONS[k].value_type) else list(a)) for k, a in acts.items()},
            "state_step": z["ckpt_t"],
            "qpos": list(z["qpos"]),
            "qvel": list(z["qvel"]),
        }
    return pa.Table.from_pylist([row], TRAJECTORIES)


def rollouts(run: Run, studies: tuple[str, ...] = ("rollouts", "first_replay")) -> pa.Table:
    """All rollouts of a run, also the excluded ones, which have no outcome (null)."""
    originals = {(r["task"], r["episode"]): r for r in map(read_json, _episode_files(run))}
    timed, rows = studies == ("timed",), []
    for study in studies:
        for directory, reason in ((run.dir / study, None), (run.dir / "excluded" / study, "camera_failure")):
            for f in sorted(directory.glob("*/*.json")):
                r = read_json(f)
                original = originals[r["task"], r["episode"]]
                why = reason or ("software_error" if "error" in r else "pose_overlap" if r["excluded"] else None)
                assert why or r["replay_ok"], f
                del r["excluded"]
                if why:
                    r.update(success=None, success_step=None)
                row = {
                    **_where(run, r["task"]),
                    "env_seed": original["env_seed"],
                    "horizon": original["horizon"],
                    "original_success": original["success"],
                    **r,
                    "valid": why is None,
                    "exclusion_reason": why,
                }
                assert (row["horizon"], row["original_success"]) == (original["horizon"], original["success"]), f
                if not timed:
                    row = {"study": study, "alarm_type": run.alarm, "extra_steps": 0, **row}
                rows.append(row)
    return _table(rows, TIMED if timed else ROLLOUTS)
