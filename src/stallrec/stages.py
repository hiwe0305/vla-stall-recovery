"""Stages of a task, as recorded by RoboCasa-Shift's StageTracker in each original episode.
Used by the study with perfect timing and by the analysis; the alarms and arms never read them."""

from __future__ import annotations

import numpy as np


def first_incomplete(rec: dict) -> int | None:
    return next((int(e["stage_idx"]) for e in rec["events"] if e["completed_step"] is None), None)


def stage_start(rec: dict, k: int) -> int:
    """Step at which stage k was entered: the completion of stage k - 1, or 0."""
    return 0 if k == 0 else int(rec["events"][k - 1]["completed_step"])


def completed_by(events: list[dict], t: int) -> int:
    """Number of stages completed at or before step t."""
    return sum(e.get("completed_step") is not None and e["completed_step"] <= t for e in events)


def stall_thresholds(episodes: dict[str, list[dict]], factor: float, min_steps: int) -> dict:
    """task -> [longest normal duration of each stage]: factor x the 90th percentile of its
    durations in successful episodes. A stage no successful episode went through gets the whole
    step limit, so its failures are not used."""
    out = {}
    for task, recs in episodes.items():
        out[task] = []
        for k in range(recs[0]["num_stages"]):
            d = [
                r["events"][k]["completed_step"] - stage_start(r, k)
                for r in recs
                if r["success"] and r["events"][k]["completed_step"] is not None
            ]
            out[task].append(
                int(max(min_steps, np.ceil(factor * np.percentile(d, 90)))) if d else int(recs[0]["horizon"])
            )
    return out


def stage_medians(episodes: dict[str, list[dict]]) -> tuple[dict, dict]:
    """Median duration of each (task, stage) and median length of each task, over successes."""
    durations, length = {}, {}
    for task, recs in episodes.items():
        wins = [r for r in recs if r["success"]]
        if wins:
            length[task] = float(np.median([r["success_step"] for r in wins]))
        for r in wins:
            for e in r.get("events") or []:
                if e.get("completed_step") is not None:
                    durations.setdefault((task, e["stage_idx"]), []).append(e["completed_step"] - e["entered_step"])
    return {k: float(np.median(v)) for k, v in durations.items()}, length
