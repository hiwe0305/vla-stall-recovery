"""The table behind the audit: one row per stall (an alarm in an original episode) that has
rollouts of all three arms."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..config import AUDIT, Run, get_run
from ..records import load_episodes, load_meta, load_rollouts, valid
from ..stages import completed_by, stage_medians

ARMS = ("continue", "requery", "home")


@dataclass
class Stall:
    run: str
    task: str
    episode: int
    scene: int  # environment seed: the starting scene
    kitchen: tuple[int, int]  # layout and style
    horizon: int  # step limit
    alarm: int
    original_success: bool
    stage: int  # stages completed at the alarm
    stage_name: str | None  # the stage the robot stalled in
    stages_left: int
    rollouts: dict[str, list[dict]] = field(repr=False)  # arm -> records, in seed order

    def success(self, arm: str) -> float:
        return float(np.mean([r["success"] for r in self.rollouts[arm]]))

    def stage_done(self, arm: str) -> float:
        """How often the stalled stage was completed after the alarm."""
        return float(np.mean([(r.get("completed_stages") or 0) > self.stage for r in self.rollouts[arm]]))

    @property
    def first_returns(self) -> list[dict]:
        return [r["recoveries"][0] for r in self.rollouts["home"] if r.get("recoveries")]

    @property
    def return_steps(self) -> float:
        return float(np.mean([r["steps"] for r in self.first_returns]))

    @property
    def return_error(self) -> float:
        """Distance from the start pose at the end of the return, in metres."""
        return float(np.median([r["pos_err_m"] for r in self.first_returns]))

    @property
    def group(self) -> str:
        """false alarm: the original episode succeeded; otherwise uncertain or lost, by whether
        any of the Continue rollouts succeeded."""
        if self.original_success:
            return "false_alarm"
        return "uncertain" if self.success("continue") > 0 else "lost"


def by_stall(rollouts: list[dict]) -> dict[tuple[str, int], dict[str, list[dict]]]:
    """(task, episode) -> arm -> valid records in seed order."""
    out = defaultdict(lambda: defaultdict(list))
    for r in sorted((r for r in rollouts if valid(r)), key=lambda r: r["j"]):
        out[r["task"], r["episode"]][r["arm"]].append(r)
    return out


def load_stalls(run: Run) -> list[Stall]:
    episodes = load_episodes(run)
    _, length = stage_medians(episodes)  # the tasks the policy can do at all
    recs = {(r["task"], r["episode"]): r for v in episodes.values() for r in v}
    out = []
    for (task, episode), arms in sorted(by_stall(load_rollouts(run)).items()):
        if task not in length or not all(a in arms for a in ARMS):
            continue
        rec, meta = recs[task, episode], load_meta(run, task, episode)
        alarm = int(arms["home"][0]["alarm"])
        stage = completed_by(rec["events"], alarm)
        out.append(
            Stall(
                run=run.name,
                task=task,
                episode=episode,
                scene=rec["env_seed"],
                kitchen=(meta["layout_id"], meta["style_id"]),
                horizon=rec["horizon"],
                alarm=alarm,
                original_success=bool(rec["success"]),
                stage=stage,
                stage_name=next((e["stage_name"] for e in rec["events"] if e["stage_idx"] == stage), None),
                stages_left=rec["num_stages"] - stage,
                rollouts={a: arms[a] for a in ARMS},
            )
        )
    return out


def load_audit() -> list[Stall]:
    return [s for name in AUDIT for s in load_stalls(get_run(name))]
