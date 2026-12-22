"""A small deterministic stand-in for RoboCasa, robosuite and MuJoCo, for testing the logic of the
rollouts without a simulator. Everything that must not change silently feeds back into the state:
the goals and the posture of the arm controller, the sampling clocks of the sensors (part of the
observation) and the gripper command."""

from __future__ import annotations

import hashlib
import sys
import types

import numpy as np

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
N_OBJECTS, N_FIXTURES = 2, 3
N_Q = 13 + N_FIXTURES + 7 * N_OBJECTS


def digest(*arrays) -> int:
    h = hashlib.md5()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return int.from_bytes(h.digest()[:4], "little")


class Observable:
    def __init__(self):
        self._sampling_timestep, self._time_since_last_sample, self._sampled = 0.05, 0.0, False
        self.enabled = True

    def is_enabled(self):
        return self.enabled


class Arm:
    def __init__(self):
        self.initial_joint = np.zeros(7)


class Native:
    """The robosuite environment."""

    def __init__(self, task):
        self.task, self.horizon, self.ignore_done = task, 1000, False
        names = (
            [f"robot0_j{i}" for i in range(11)]
            + ["gripper0_f0", "gripper0_f1"]
            + ["door"] * N_FIXTURES
            + ["obj"] * N_OBJECTS
        )
        model = types.SimpleNamespace(
            njnt=len(names),
            joint_names=names,
            jnt_type=[3] * (len(names) - N_OBJECTS) + [0] * N_OBJECTS,
            jnt_qposadr=list(range(len(names))),
            jnt_dofadr=list(range(len(names))),
            geom_bodyid=[0, 1],
            geom_rgba=np.ones((2, 4)),
            site_rgba=np.ones((1, 4)),
            body_names=["robot0_hand", "counter"],
        )
        data = types.SimpleNamespace(qpos=np.zeros(N_Q), qvel=np.zeros(N_Q))
        data._data = data
        self.sim = types.SimpleNamespace(data=data, model=types.SimpleNamespace(_model=model), forward=self.contacts)
        self.arm = Arm()
        controller = types.SimpleNamespace(part_controllers={"right": self.arm})
        self.robots = [types.SimpleNamespace(composite_controller=controller)]
        self._observables = {k: Observable() for k in ("joints", *(f"{c}_image" for c in CAMERAS))}

    def set_ep_meta(self, meta):
        self.meta = meta

    def get_ep_meta(self):
        return {"object_cfgs": [{}] * N_OBJECTS, "layout_id": 1, "style_id": 2, "path": "/x/third_party/robocasa/a.xml"}

    def modify_observable(self, name, attribute, value):
        o = self._observables[name]
        if value and not o.enabled:
            o._time_since_last_sample, o._sampled = 0.0, False
        o.enabled = value

    def contacts(self):
        q = self.sim.data.qpos
        depth = 0.02 * abs(np.sin(50 * q[4]))
        self.sim.data.ncon = 1
        self.sim.data.contact = [types.SimpleNamespace(geom1=0, geom2=1, dist=-depth)]

    def tick(self, dt):
        for o in self._observables.values():
            if o.enabled:
                o._time_since_last_sample, o._sampled = round(o._time_since_last_sample + dt, 6), not o._sampled

    def _get_observations(self, force_update=False):
        if force_update:
            self.tick(0.002)
        return None


class Gym:
    """The RoboCasa gym wrapper."""

    def __init__(self, task):
        self.env, self.enable_render, self.unwrapped = Native(task), True, self

    def reset(self, seed=None):
        n = self.env
        rng = np.random.default_rng(seed)
        n.sim.data.qpos = np.round(rng.normal(size=N_Q) * 0.1, 6)
        for i in range(N_OBJECTS):
            n.sim.data.qpos[N_Q - 7 * (i + 1) + 3 : N_Q - 7 * (i + 1) + 7] = [1, 0, 0, 0]
        n.sim.data.qvel = np.zeros(N_Q)
        n.goal, n.t, n.progress, n.arm.initial_joint = np.array(n.sim.data.qpos[:11]), 0, 0.0, np.zeros(7)
        n.rng_key = int(seed)
        for o in n._observables.values():
            o._time_since_last_sample, o._sampled, o.enabled = 0.0, False, True
        self.enable_render = True
        n.contacts()
        return self.get_observation(None), {}

    def step(self, a):
        n, q = self.env, self.env.sim.data.qpos
        n.t += 1
        base = np.asarray(a["action.base_motion"], float)
        if float(np.asarray(a["action.control_mode"])[0]) > 0.5:
            c, s = np.cos(q[2]), np.sin(q[2])
            q[0] += 0.02 * (c * base[0] - s * base[1])
            q[1] += 0.02 * (s * base[0] + c * base[1])
            q[2] += 0.03 * base[2]
            n.goal[:3] = q[:3]
        else:
            n.goal[3] += 0.01 * base[3]
            n.goal[4:7] += 0.05 * np.asarray(a["action.end_effector_position"], float)
            n.goal[7:10] += 0.2 * np.asarray(a["action.end_effector_rotation"], float)
        new = q[3:11] + 0.6 * (n.goal[3:11] - q[3:11])
        new[1:] += 0.02 * (n.arm.initial_joint - q[4:11])
        n.sim.data.qvel[3:11] = new - q[3:11]
        q[3:11] = new
        closed = float(np.asarray(a["action.gripper_close"])[0] > 0.5)
        q[11:13] += 0.3 * (closed - q[11:13])
        luck = np.random.default_rng([n.rng_key, n.t, digest(np.round(q[:11], 9))]).random()
        if luck < 0.004:  # the robot moves something
            q[-7] += 0.03
            n.progress += 1
        if luck > 0.997:
            q[13] += 0.05
        n.tick(0.05)
        n.contacts()
        return self.get_observation(None), float(n.progress >= 4), False, False, {}

    def get_observation(self, _):
        n = self.env
        clocks = [(o._time_since_last_sample % 0.05, o._sampled) for o in n._observables.values() if o.enabled]
        state = np.r_[n.sim.data.qpos, np.ravel(clocks)]
        obs = {f"video.{c}": np.full((4, 4, 3), digest(state) % 251, np.uint8) for c in CAMERAS}
        for k, w in (
            ("base_position", 3),
            ("base_rotation", 4),
            ("end_effector_position_relative", 3),
            ("end_effector_rotation_relative", 4),
            ("gripper_qpos", 2),
        ):
            obs[f"state.{k}"] = np.resize(state, w + 5)[5:]
        obs["state.clock"] = np.ravel(clocks)
        return obs

    def close(self):
        pass


class Tracker:
    """Three stages; each is done after one more piece of progress."""

    def __init__(self, spec):
        self.done = []

    @property
    def completed_count(self):
        return len(self.done)

    def update(self, native, step):
        while len(self.done) < min(3, int(native.progress)):
            self.done.append(step)

    def summary(self, success=None, episode_steps=None):
        ends = self.done + [None] * (3 - len(self.done))
        starts = [0, *ends[:2]]
        return {
            "num_stages": 3,
            "tracker_errors": [],
            "stage_events": [
                {"stage_idx": i, "stage_name": f"s{i}", "atomic_skill": "x", "entered_step": s, "completed_step": e}
                for i, (s, e) in enumerate(zip(starts, ends))
                if s is not None
            ]
            + [
                {
                    "stage_idx": i,
                    "stage_name": f"s{i}",
                    "atomic_skill": "x",
                    "entered_step": None,
                    "completed_step": None,
                }
                for i in range(3)
                if starts[i] is None
            ],
        }


class Policy:
    """Actions depend on the observation (with its history and clocks), on the seed and, for a policy
    with a memory, on every earlier query of the rollout."""

    def __init__(self, chunk, stateful):
        self.size, self.stateful, self.memory, self.calls = chunk, stateful, 0, 0

    def begin(self, stream):
        self.memory = 0

    def chunk(self, obs, seed, warm=False):
        self.calls += 1
        arrays = [np.asarray(v) for o in (obs, *obs.get("history", ())) for k, v in sorted(o.items()) if k != "history"]
        key = digest(*arrays)
        if self.stateful:
            self.memory = (self.memory * 31 + key) % (2**31)
        rng = np.random.default_rng([key, seed, self.memory])
        mode, closed = (
            float(rng.random() < 0.2),
            float(rng.random() < 0.5 if rng.random() < 0.08 else obs["state.gripper_qpos"][0] > 0.5),
        )
        out = []
        for _ in range(self.size):
            v = rng.normal(size=10).astype(np.float32) * 0.4
            out.append(
                {
                    "action.base_motion": v[:4],
                    "action.control_mode": np.array([mode], np.float32),
                    "action.end_effector_position": v[4:7],
                    "action.end_effector_rotation": v[7:10],
                    "action.gripper_close": np.array([closed], np.float32),
                }
            )
        return out


def hand_pose(ep):
    from scipy.spatial.transform import Rotation

    q = ep.native.sim.data.qpos
    return np.array(q[4:7]) + [0, 0, q[3]], Rotation.from_rotvec(0.3 * np.array(q[7:10])).as_matrix()


def hand_pose_at(ep, q_robot):
    from scipy.spatial.transform import Rotation

    sync_controllers(ep)
    return np.array(q_robot[4:7]) + [0, 0, q_robot[3]], Rotation.from_rotvec(0.3 * np.array(q_robot[7:10])).as_matrix()


def sync_controllers(ep):
    ep.native.goal = np.array(ep.native.sim.data.qpos[:11])


def install(monkeypatch=None) -> None:
    """Put the stand-ins where the imports of stallrec.sim look for them."""

    def module(name, **attributes):
        m = types.ModuleType(name)
        m.__dict__.update(attributes)
        if monkeypatch:
            monkeypatch.setitem(sys.modules, name, m)
        else:
            sys.modules[name] = m
        return m

    module("gymnasium", make=lambda name, **k: Gym(name.split("/")[1]))
    module("robocasa", __path__=["/x/third_party/robocasa/robocasa"])
    module("robocasa.wrappers")
    module("robocasa.wrappers.gym_wrapper")
    module("robocasa_shift")
    module("robocasa_shift.stage_tracking", StageTracker=Tracker, get_task_stage_spec=lambda task, split: task)
    module("robocasa_shift.perturbations")
    module("robocasa_shift.perturbations.base", sim_state_fingerprint=lambda n: f"{digest(n.sim.data.qpos):08x}")
    kinds = types.SimpleNamespace(mjOBJ_JOINT="joint_names", mjOBJ_BODY="body_names")
    module("mujoco", mjtObj=kinds, mj_id2name=lambda m, kind, i: getattr(m, kind)[i])
