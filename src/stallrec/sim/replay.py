"""Back to a stored step of an original episode, by replaying its actions from the same reset.

Setting the simulator state would not be enough: the task counters of RoboCasa, the goals of the
controllers and the ramp of the gripper command are not part of it."""

from __future__ import annotations

import numpy as np

from ..config import Run
from ..policies.spec import SPECS
from ..records import load_meta, load_trace, read_json
from ..seeds import call_seed
from .episode import Episode

SAME_RESET = 1e-6  # with allow_rounding: largest difference of a rebuilt reset


class Replayer:
    """Rebuilds original episodes; keeps the environment while the episode stays the same.

    By default the reset and every stored state on the way must be reproduced bit by bit. Another
    CPU or library build gives rounding differences (about 1e-17 at the reset) that grow along the
    way: with allow_rounding=True a reset within 1e-6 is accepted, and the stored state is put back
    every 10 steps. `worst` then reports the largest drift between two stored states."""

    def __init__(self, run: Run, allow_rounding: bool = False, episode_class: type[Episode] = Episode):
        self.run, self.spec, self.allow_rounding = run, SPECS[run.policy], allow_rounding
        self.episode_class = episode_class
        self.key, self.env = None, None

    def load(self, task: str, episode: int) -> tuple[dict, dict, dict]:
        rec = read_json(self.run.episodes_dir / task / f"{episode:03d}.json")
        return rec, load_meta(self.run, task, episode), load_trace(self.run, task, episode)

    def drop_env(self) -> None:
        self.key, self.env = None, None

    def reset(self, rec: dict, meta: dict, trace: dict) -> Episode | None:
        """The episode at step 0, or None if its reset is not reproduced."""
        key = (rec["task"], rec["episode"])
        for fresh in (self.key != key, True):
            if fresh and self.env is not None:
                self.env.close()
                self.env = None
            ep = self.episode_class(rec["task"], meta, rec["env_seed"], self.spec, env=None if fresh else self.env)
            self.env, self.key = ep.env, key
            if ep.hash == rec["state_hash"]:
                return ep
            q0 = trace["states"][0][0]
            if (
                self.allow_rounding
                and q0.shape == ep.state()[0].shape
                and np.abs(ep.state()[0] - q0).max() < SAME_RESET
            ):
                return ep
        return None

    def replay(self, ep: Episode, trace: dict, upto: int, policy=None, seed: int = 0) -> tuple[bool, float]:
        """Replay to step `upto`; (reproduced, largest difference from a stored state).

        The cameras are off, except where the policy looks: at the last step, so that its first
        observation is taken as in an uninterrupted episode; over the observation window (XR-1); and
        at every earlier query of a policy with a memory, which is asked again (REKI-2B)."""
        chunk = self.spec.chunk
        warm = self.spec.stateful and policy is not None
        if warm and (ep.t != 0 or upto % chunk):
            raise ValueError(f"the memory can only be rebuilt from step 0 to a query, not to {upto}")
        worst = 0.0
        ep.cameras_off()
        while ep.t < upto:
            if warm and ep.t % chunk == 0:
                policy.chunk(ep.obs, call_seed(seed, ep.t // chunk), warm=True)
            step = ep.t + 1
            query = warm and step < upto and step % chunk == 0
            window = bool(self.spec.window) and step > upto - self.spec.window
            render = step == upto or query or window
            if render and not ep.gym.enable_render:
                ep.cameras_on()
            ep.step(trace["actions"][ep.t], render=render)
            if query and not window:
                ep.cameras_off()
            if ep.t in trace["states"]:
                q, v = trace["states"][ep.t]
                now = ep.state()
                worst = max(worst, float(np.abs(now[0] - q).max()), float(np.abs(now[1] - v).max()))
                if self.allow_rounding:
                    ep.set_state(q, v)
        if not ep.gym.enable_render:  # nothing to replay
            ep.refresh()
        return self.allow_rounding or worst == 0.0, worst
