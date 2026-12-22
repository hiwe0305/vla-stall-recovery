"""Which rollouts a run consists of, from its original episodes alone.

Online arms (the audit), all from the first alarm of an episode:
  continue            the policy finishes its chunk and carries on
  requery             drop the rest of the chunk, query the policy at once
  home                drive back to the start pose, then query
  home_reset_memory   home, and the policy's memory is cleared after the return (REKI-2B)
  home_jointpath      home, with a joint-space controller
  lookback, last_grip_change, stage_start
                      drive back to an earlier pose: 150 steps before, at the last change of the
                      gripper command, or at the last completed stage
  lift                lift the hand
  same_seed           continue with the seed of the original episode (checks repeatability)

Timed arms (Table 1): see TIMED."""

from __future__ import annotations

import numpy as np

from .alarms import alarms
from .config import CONFIGS, Run, protocol
from .policies.spec import SPECS
from .records import load_episodes
from .seeds import FIRST_ONLINE, policy_seed
from .stages import first_incomplete, stage_start, stall_thresholds

CONTINUING = ("continue", "same_seed")

# arm -> (where the robot goes, how). "placed": the joints are set; "driven": a controller moves it.
TIMED = {
    "stay": (None, None),
    "lift": (None, "lift"),
    "lookback_placed": ("lookback", "placed"),
    "grip_change_placed": ("grip_change", "placed"),
    "home_placed": ("home", "placed"),
    "stage_start_placed": ("stage_start", "placed"),
    "scene_at_stage_start": (None, None),  # the replay stops at the start of the stage
    "home_driven": ("home", "driven"),
    "stage_start_driven": ("stage_start", "driven"),
    "home_jointpath": ("home", "jointpath"),
    "control": (None, None),  # successful episodes from the start of a stage: the restore works
}


def next_call(step: int, chunk: int) -> int:
    """First scheduled query of the policy at or after a step."""
    return -(-step // chunk) * chunk


def online_items(run: Run) -> list[dict]:
    spec = SPECS[run.policy]
    listed = None
    if run.items:
        text = (CONFIGS / "items" / run.items).read_text()
        listed = {tuple(line.split()) for line in text.splitlines() if line and not line.startswith("#")}
    found, items = alarms(run), []
    for task, recs in load_episodes(run).items():
        for r in recs:
            a = found[task, r["episode"]]
            if a["alarm"] is None:
                continue
            for arm, n in run.arms.items():
                # a policy with a memory can only be branched at one of its scheduled queries
                at_call = arm in CONTINUING or spec.stateful
                start = next_call(a["alarm"], spec.chunk) if at_call else a["alarm"]
                if start >= r["steps"]:  # the episode ended first: nothing left to continue
                    continue
                for j in range(n):
                    if listed is not None and (task, str(r["episode"]), arm, str(j)) not in listed:
                        continue
                    same = arm == "same_seed"
                    items.append(
                        {
                            "task": task,
                            "episode": r["episode"],
                            "arm": arm,
                            "j": j,
                            "alarm": a["alarm"],
                            "start": start,
                            "threshold": a["threshold"],
                            "original_success": r["success"],
                            "policy_seed": r["policy_seed"]
                            if same
                            else policy_seed(task, r["episode"], FIRST_ONLINE + j),
                            "first_call": start // spec.chunk if same else 0,
                        }
                    )
    return items


def timed_items(run: Run) -> list[dict]:
    """Failed episodes whose stalled stage has run 1.5 x longer than normal, with at least 100
    steps left. Only `scene_at_stage_start` starts earlier, at the start of the stage."""
    cfg = protocol()["timed"]
    episodes = load_episodes(run)
    limit = stall_thresholds(episodes, cfg["stall_factor"], cfg["stall_min_steps"])
    rng = np.random.default_rng(0)
    items = []

    def add(r, arm, n, k, start):
        for j in range(n):
            items.append(
                {
                    "task": r["task"],
                    "episode": r["episode"],
                    "arm": arm,
                    "j": j,
                    "stage": k,
                    "stage_start": stage_start(r, k),
                    "start": int(start),
                    "steps_left": r["horizon"] - int(start),
                    "policy_seed": policy_seed(r["task"], r["episode"], j),
                }
            )

    for recs in episodes.values():
        for r in recs:
            k = None if r["success"] else first_incomplete(r)
            if k is None:
                continue
            stall = stage_start(r, k) + limit[r["task"]][k]
            add(r, "scene_at_stage_start", cfg["arms"]["scene_at_stage_start"], k, stage_start(r, k))
            if stall <= r["horizon"] - protocol()["alarm"]["min_steps_left"]:
                for arm, n in cfg["arms"].items():
                    if arm != "scene_at_stage_start":
                        add(r, arm, n, k, stall)
        wins = [r for r in recs if r["success"] and r["num_stages"] > 1]
        for i in sorted(rng.permutation(len(wins))[: cfg["controls_per_task"]]):
            k = int(rng.integers(1, wins[i]["num_stages"]))
            add(wins[i], "control", cfg["arms"]["stay"], k, stage_start(wins[i], k))
    return items
