"""REKI-2B (kyutai/reki-2b-robocasa365): 20 actions per query, with a memory.

The action expert keeps register tokens of its last two calls, and these attend to those of the
calls before them, so the memory depends on every earlier call of the episode. It does not depend
on the flow noise (the registers do not attend to the noisy actions). Therefore:
  * the server keeps one register cache per rollout and puts it into the model before each call;
  * a rollout that starts in the middle of an episode rebuilds its memory by repeating the earlier
    calls on the replayed observations ("warm" calls, stallrec/sim/replay.py);
  * the flow noise is drawn on the CPU from the seed of the call.
The model runs uncompiled: the compiled expert reads one register cache at fixed addresses.

Inputs follow REKI's own RoboCasa365 server (scripts/eval/robocasa365_sim_server.py)."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np

CAMERAS = {
    "camera_top": "video.robot0_agentview_left",
    "camera_wrist_left": "video.robot0_eye_in_hand",
    "camera_side_1": "video.robot0_agentview_right",
}
STATE_KEYS = (
    ("state.base_position", 3),
    ("state.base_rotation", 4),
    ("state.end_effector_position_relative", 3),
    ("state.end_effector_rotation_relative", 4),
    ("state.gripper_qpos", 2),
)
ACTION_SLICES = {
    "action.base_motion": (0, 4),
    "action.control_mode": (4, 5),
    "action.end_effector_position": (5, 8),
    "action.end_effector_rotation": (8, 11),
    "action.gripper_close": (11, 12),
}
MAX_STREAMS = 256  # register caches kept (a few KB each); the oldest go first


def inputs(obs: dict) -> tuple[dict, np.ndarray, str]:
    images = {k: np.ascontiguousarray(np.asarray(obs[v], dtype=np.uint8)) for k, v in CAMERAS.items()}
    state = np.concatenate([np.asarray(obs[k], dtype=np.float32).reshape(n) for k, n in STATE_KEYS])
    return images, state, str(obs.get("annotation.human.task_description", ""))


def split_action(a: np.ndarray) -> dict:
    return {k: np.asarray(a[i:j], dtype=np.float32) for k, (i, j) in ACTION_SLICES.items()}


class Reki:
    def __init__(self, path: Path, device: str = "cuda"):
        import torch
        from reki import RekiPolicy

        self.p = RekiPolicy.from_pretrained(str(path), device=device, compile=False)
        spec = self.p.spec
        if list(spec.camera_keys) != list(CAMERAS) or spec.state_dim != 16 or spec.action_dim != 12:
            raise RuntimeError(f"unexpected REKI spec: {spec}")
        self.n_actions = self.p.n_action_steps
        self.gen = torch.Generator()
        flow = self.p.policy.model  # RekiFlowModel: sample_actions draws its noise here

        def noise(shape, device):
            return torch.randn(tuple(shape), generator=self.gen, dtype=torch.float32).to(device)

        flow.sample_noise = noise
        self.caches: OrderedDict = OrderedDict()

    def chunk(self, obs: dict, seed: int, stream: str = "", reset: bool = False, warm: bool = False) -> list[dict]:
        """One call of the rollout `stream`. reset: start from an empty memory. warm: only
        rebuild the memory, the actions are dropped."""
        model = self.p.policy
        if reset:
            self.caches.pop(stream, None)
            model._register_cache = None  # predict_action_chunk creates a fresh one
        elif stream in self.caches:
            model._register_cache = self.caches[stream]
        else:
            raise RuntimeError(f"stream {stream!r} has no memory: its first call needs reset")
        self.gen.manual_seed(int(seed))
        images, state, task = inputs(obs)
        a = self.p.predict(images, state, task)
        self.caches[stream] = model._register_cache
        self.caches.move_to_end(stream)
        while len(self.caches) > MAX_STREAMS:
            self.caches.popitem(last=False)
        model._register_cache = None
        return [] if warm else [split_action(a[i]) for i in range(min(self.n_actions, len(a)))]
