"""pi0.5 (LeRobot, lerobot/pi05_robocasa): 50 actions per query.

The 16-d state and the 12-d action follow robosuite's flat order. This is the order of the
checkpoint's normalization statistics (action dims 6 and 11 are binary, state dims 7-9 are the base
position), not the order of LeRobot's own RoboCasa wrapper, which puts the base first; with that
order the robot drives away from the task.
  state   end effector position (3) and quaternion (4), relative; base position (3) and
          quaternion (4); gripper (2)
  action  end effector position (3) and rotation (3), gripper (1), base x / y / yaw (3), torso (1),
          base mode (1)
The flow noise of a query is drawn on the CPU from the seed of the call."""

from __future__ import annotations

from pathlib import Path

import numpy as np

CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right")
STATE_KEYS = (
    ("state.end_effector_position_relative", 3),
    ("state.end_effector_rotation_relative", 4),
    ("state.base_position", 3),
    ("state.base_rotation", 4),
    ("state.gripper_qpos", 2),
)
ACTION_SLICES = {
    "action.end_effector_position": (0, 3),
    "action.end_effector_rotation": (3, 6),
    "action.gripper_close": (6, 7),
    "action.base_motion": (7, 11),
    "action.control_mode": (11, 12),
}


def lerobot_batch(obs: dict) -> dict:
    """RoboCasaGymEnv observation -> LeRobot batch, before the policy's preprocessor."""
    import torch

    batch = {
        f"observation.images.{c}": torch.from_numpy(np.ascontiguousarray(obs[f"video.{c}"]))
        .permute(2, 0, 1)[None]
        .float()
        / 255
        for c in CAMERAS
    }
    state = np.concatenate([np.asarray(obs.get(k, np.zeros(n)), dtype=np.float32).reshape(n) for k, n in STATE_KEYS])
    batch["observation.state"] = torch.from_numpy(state)[None]
    batch["task"] = [str(obs.get("annotation.human.task_description", ""))]
    return batch


def split_action(a: np.ndarray) -> dict:
    """Flat 12-d action (robosuite order) -> RoboCasa action dict."""
    return {k: np.asarray(a[i:j], dtype=np.float32) for k, (i, j) in ACTION_SLICES.items()}


class Pi05:
    def __init__(self, path: Path, device: str = "cuda"):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        cfg = PreTrainedConfig.from_pretrained(str(path))
        cfg.compile_model = False  # compiling takes minutes at the first call
        cfg.device = device
        self.policy = PI05Policy.from_pretrained(str(path), config=cfg).to(device).eval()
        overrides = {"device_processor": {"device": device}}
        tokenizer = path.parent / "paligemma-tokenizer"  # gated on the Hub: used from here if present
        if tokenizer.exists():
            overrides["tokenizer_processor"] = {"tokenizer_name": str(tokenizer)}
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=str(path), preprocessor_overrides=overrides
        )
        self.device = device
        self.n_actions = cfg.n_action_steps
        self.shape = (1, cfg.chunk_size, cfg.max_action_dim)
        self.action_dim = cfg.output_features["action"].shape[0]

    def chunk(self, obs: dict, seed: int) -> list[dict]:
        import torch

        noise = torch.randn(self.shape, generator=torch.Generator().manual_seed(seed))
        batch = self.pre(lerobot_batch(obs))
        with torch.inference_mode():
            a = self.policy.predict_action_chunk(batch, noise=noise.to(self.device))
        a = self.post(a[:, :, : self.action_dim].float())
        a = np.asarray(a.detach().cpu().numpy())[0]
        return [split_action(a[i]) for i in range(min(self.n_actions, len(a)))]
