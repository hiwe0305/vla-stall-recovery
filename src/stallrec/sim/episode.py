"""A RoboCasa365 environment reset to one recorded episode and stepped one control step at a time."""

from __future__ import annotations

import collections
import copy
import json
from pathlib import Path

import numpy as np

from ..policies.spec import PolicySpec

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
HISTORY_KEYS = tuple(f"video.{c}" for c in CAMERAS) + (
    "state.base_position",
    "state.base_rotation",
    "state.end_effector_position_relative",
    "state.end_effector_rotation_relative",
    "state.gripper_qpos",
)
CHECKPOINT_EVERY = 10  # steps between two stored simulator states
THIRD_PARTY = "{THIRD_PARTY}"  # stands for the local install directory in the stored scenes


def _third_party() -> str:
    import robocasa

    return str(Path(robocasa.__path__[0]).parents[1])


def localize(meta: dict) -> dict:
    """Stored scene -> scene with this machine's paths to the object models."""
    return json.loads(json.dumps(meta).replace(THIRD_PARTY, _third_party()))


def portable(meta: dict) -> dict:
    text = json.dumps(meta, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return json.loads(text.replace(_third_party(), THIRD_PARTY))


def make_env(task: str, **kwargs):
    import gymnasium as gym
    import robocasa.wrappers.gym_wrapper  # noqa: F401  registers robocasa/<task>

    return gym.make(f"robocasa/{task}", split="target", enable_render=True, **kwargs)


def state_hash(native) -> str:
    from robocasa_shift.perturbations.base import sim_state_fingerprint

    return sim_state_fingerprint(native)


def sample_scene(task: str, env_seed: int, reference_hash: str | None = None, attempts: int = 2) -> dict:
    """The scene of a seed, with RoboCasa-Shift's procedure: seeded environment and reset; try again
    in a new environment until the state matches the reference hash, if there is one."""
    for _ in range(attempts):
        env = make_env(task, seed=env_seed)
        try:
            env.reset(seed=env_seed)
            meta = portable(env.unwrapped.env.get_ep_meta())
            found = state_hash(env.unwrapped.env)
        finally:
            env.close()
        if reference_hash is None or found == reference_hash:
            break
    return meta


class NoStages:
    """Stands in for the stage tracker on tasks without a stage definition."""

    completed_count = 0

    def update(self, native, step: int) -> None:
        pass

    def summary(self, success: bool | None = None, episode_steps: int | None = None) -> dict:
        return {"num_stages": 0, "stage_events": []}


class Episode:
    def __init__(self, task: str, meta: dict, env_seed: int, spec: PolicySpec, env=None):
        from robocasa_shift.stage_tracking import StageTracker, get_task_stage_spec

        self.task, self.spec = task, spec
        self.env = env or make_env(task)
        self.gym = self.env.unwrapped
        self.native = self.gym.env
        self.native.set_ep_meta(copy.deepcopy(localize(meta)))
        self.obs, _ = self.gym.reset(seed=env_seed)
        self.t = 0
        self.success_step: int | None = None
        self.limit: int | None = None  # scripted motions stop at this step
        self.window = collections.deque(maxlen=spec.window) if spec.window else None
        self._remember()
        try:
            self.tracker = StageTracker(get_task_stage_spec(task, "target"))
        except KeyError:
            self.tracker = NoStages()
        self.tracker.update(self.native, 0)
        self.hash = state_hash(self.native)

    # ------------------------------------------------------------------------------- stepping

    def step(self, action: dict, render: bool = True) -> bool:
        """One control step; True if the task is solved in it."""
        obs, reward, _, _, _ = self.gym.step(dict(action))
        if render:
            self.obs = obs
            self._remember()
        self.t += 1
        self.tracker.update(self.native, self.t)
        if reward > 0 and self.success_step is None:
            self.success_step = self.t
        return reward > 0

    def script_step(self, action: dict) -> bool | None:
        """One step of a scripted motion, without cameras; None once the step limit is reached."""
        if self.limit is not None and self.t >= self.limit:
            return None
        return self.step(action, render=False)

    def extend(self, end: int) -> None:
        """Let the environment run past its own step limit."""
        self.native.ignore_done = True
        self.native.horizon = max(int(getattr(self.native, "horizon", 0) or 0), end + 1)

    def state(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.native.sim.data
        return np.array(d.qpos, dtype=np.float64), np.array(d.qvel, dtype=np.float64)

    def set_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        d = self.native.sim.data
        d.qpos[:], d.qvel[:] = qpos, qvel
        self.native.sim.forward()

    def stage_events(self) -> list[dict]:
        return self.tracker.summary()["stage_events"]

    def close(self) -> None:
        self.env.close()

    # --------------------------------------------------------------------------- observations

    def _remember(self) -> None:
        if self.window is not None:
            self.window.append({k: np.array(self.obs[k]) for k in HISTORY_KEYS})

    def policy_obs(self) -> dict:
        """The input of the policy: the observation, and its history if the policy uses one (near
        the start of the episode the oldest observation is repeated)."""
        if self.window is None:
            return self.obs
        last, n, stride = len(self.window) - 1, self.spec.history, self.spec.stride
        return {**self.obs, "history": [self.window[max(0, last - (n - 1 - i) * stride)] for i in range(n)]}

    def cameras_off(self) -> None:
        """Switch rendering off (much faster; the physics does not depend on it)."""
        for c in CAMERAS:
            self.native.modify_observable(f"{c}_image", "enabled", False)
        self.gym.enable_render = False

    def cameras_on(self) -> None:
        """Switch rendering on for the next step. A camera that is enabled again restarts its
        sampling clock and would be read at another physics step than in an uninterrupted episode,
        so it takes over the clock of the observables that stayed on."""
        observables = self.native._observables
        clock = {
            o._sampling_timestep: (o._time_since_last_sample, o._sampled)
            for o in observables.values()
            if o.is_enabled()
        }
        for c in CAMERAS:
            self.native.modify_observable(f"{c}_image", "enabled", True)
            o = observables[f"{c}_image"]
            o._time_since_last_sample, o._sampled = clock[o._sampling_timestep]
        self.gym.enable_render = True

    def refresh(self) -> None:
        """Observation of the current state, after a scripted motion. robosuite's forced update also
        advances every sampling clock by one physics step (2 ms); the clocks are put back. The
        history starts again."""
        observables = self.native._observables
        if not self.gym.enable_render:
            self.cameras_on()
        clock = {k: (o._time_since_last_sample, o._sampled) for k, o in observables.items() if o.is_enabled()}
        self.obs = self.gym.get_observation(self.native._get_observations(force_update=True))
        if self.window is not None:
            self.window.clear()
            self._remember()
        for k, c in clock.items():
            observables[k]._time_since_last_sample, observables[k]._sampled = c
