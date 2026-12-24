"""Paths and settings: configs/protocol.toml (shared) and configs/runs.toml (per run)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 (the simulator environment)
    import tomli as tomllib

ROOT = Path(os.environ.get("STALLREC_ROOT", Path(__file__).resolve().parents[2]))
CONFIGS = ROOT / "configs"
DATA = Path(os.environ.get("STALLREC_DATA", ROOT / "data"))
CHECKPOINTS = Path(os.environ.get("STALLREC_CHECKPOINTS", ROOT / "checkpoints"))
OUTPUTS = Path(os.environ.get("STALLREC_OUTPUTS", ROOT / "outputs"))
RESULTS = ROOT / "results"

# The eleven runs of the audit and what they are pooled into.
GROOT_DISCOVERY = ("gr00t_full", "gr00t_full_fresh", "gr00t_30p", "gr00t_10p", "gr00t_10p_fresh")
OTHER_DISCOVERY = ("pi05", "reki", "xr1")
HELD_OUT = ("gr00t_full_heldout", "gr00t_full_heldout_scene", "xr1_heldout")
OTHER_POLICIES = (*OTHER_DISCOVERY, "xr1_heldout")
# The order in which stalls enter the bootstrap; another order gives the same estimates, but moves
# some interval limits by about 0.1 points.
AUDIT = (
    "gr00t_full",
    "gr00t_full_heldout",
    "gr00t_full_fresh",
    "gr00t_full_heldout_scene",
    "gr00t_30p",
    "gr00t_10p",
    "gr00t_10p_fresh",
    "pi05",
    "reki",
    "xr1",
    "xr1_heldout",
)
TABLE_ORDER = GROOT_DISCOVERY + OTHER_DISCOVERY + HELD_OUT


@dataclass(frozen=True)
class Run:
    name: str
    label: str
    policy: str
    checkpoint: str
    seeds: str
    tasks: tuple[str, ...]
    episodes: int
    alarm: str
    arms: dict[str, int] = field(hash=False)
    alarm_tasks: tuple[str, ...] = ()
    episodes_of: str | None = None
    scenes_of: str | None = None
    extra_steps: int = 0
    items: str | None = None
    main: tuple[str, str] | None = None

    @property
    def dir(self) -> Path:
        return DATA / "runs" / self.name

    @property
    def episodes_dir(self) -> Path:
        """Original episodes; a run may reuse those of another run."""
        return DATA / "runs" / (self.episodes_of or self.name) / "episodes"

    def rollout_path(self, task: str, episode: int, arm: str, j: int, study: str = "rollouts") -> Path:
        return self.dir / study / task / f"{episode:03d}_{arm}_{j}.json"


@cache
def protocol() -> dict:
    return tomllib.loads((CONFIGS / "protocol.toml").read_text())


@cache
def runs() -> dict[str, Run]:
    table = tomllib.loads((CONFIGS / "runs.toml").read_text())
    return {
        name: Run(name=name, **{k: tuple(v) if isinstance(v, list) else v for k, v in r.items()})
        for name, r in table.items()
    }


def get_run(name: str) -> Run:
    if name not in runs():
        raise SystemExit(f"unknown run {name!r}; known: {', '.join(runs())}")
    return runs()[name]
