"""Xiaomi-Robotics-1 (XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365): 16 actions per query.

Its only context is a window of four observations, at t - 6, t - 4, t - 2 and t, which the workers
send with the current one. Inputs, prompt and action decoding follow XR-1's own RoboCasa365
evaluator (eval_robocasa365/entry.py, Apache-2.0):
  state   14-d, end effector first: position (3) and axis-angle rotation (3), relative; gripper
          (2); base position (3) and rotation (3); padded with zeros to the model's 60
  images  left, right and wrist camera, each a 4-frame video, center crop 0.95
  action  end effector position (3) and rotation (3), gripper (1), base motion (4), base mode (1)
Its flow noise comes from the default GPU generator, which is seeded before each call."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROBOT_TYPE = "robocasa365"
STATE_DIM, ACTION_DIM, N_ACTIONS = 60, 12, 16
CROP = 0.95
CAMERAS = ("video.robot0_agentview_left", "video.robot0_agentview_right", "video.robot0_eye_in_hand")
ACTION_SLICES = {
    "action.end_effector_position": (0, 3),
    "action.end_effector_rotation": (3, 6),
    "action.gripper_close": (6, 7),
    "action.base_motion": (7, 11),
    "action.control_mode": (11, 12),
}


def axis_angle(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.zeros(3, dtype=np.float32)
    q = q / n
    if q[3] < 0:
        q = -q
    s = np.linalg.norm(q[:3])
    if s < 1e-12:
        return np.zeros(3, dtype=np.float32)
    return (q[:3] / s * 2.0 * np.arctan2(s, np.clip(q[3], -1.0, 1.0))).astype(np.float32)


def state14(o: dict) -> np.ndarray:
    s = np.concatenate(
        [
            np.asarray(o["state.end_effector_position_relative"], dtype=np.float32).reshape(-1),
            axis_angle(o["state.end_effector_rotation_relative"]),
            np.asarray(o["state.gripper_qpos"], dtype=np.float32).reshape(-1),
            np.asarray(o["state.base_position"], dtype=np.float32).reshape(-1),
            axis_angle(o["state.base_rotation"]),
        ]
    ).astype(np.float32)
    if s.shape != (14,):
        raise ValueError(f"expected a 14-d state, got {s.shape}")
    return s


def crop(img: np.ndarray):
    from PIL import Image

    im = Image.fromarray(np.asarray(img, dtype=np.uint8))
    w, h = im.size
    cw, ch = max(1, int(w * CROP)), max(1, int(h * CROP))
    left, top = (w - cw) // 2, (h - ch) // 2
    return im.crop((left, top, left + cw, top + ch)).resize((w, h), getattr(Image, "Resampling", Image).BILINEAR)


def messages(hist: list[dict], task: str) -> list[dict]:
    v = {k: [crop(o[k]) for o in hist] for k in CAMERAS}
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Left camera: "},
                {"type": "video", "video": v[CAMERAS[0]]},
                {"type": "text", "text": "\nRight camera: "},
                {"type": "video", "video": v[CAMERAS[1]]},
                {"type": "text", "text": "\nWrist camera: "},
                {"type": "video", "video": v[CAMERAS[2]]},
                {"type": "text", "text": f"\n\nGenerate robot actions for the task:\n{task} /no_cot"},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "<cot></cot>"}]},
    ]


class XiaomiRobotics1:
    def __init__(self, path: Path, device: str = "cuda"):
        import torch
        from transformers import AutoModel, AutoProcessor

        src = str(path)
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(src, trust_remote_code=True, use_fast=False)
        if ROBOT_TYPE not in self.proc.list_robot_types():
            raise RuntimeError(f"robot type {ROBOT_TYPE} not in {self.proc.list_robot_types()}")
        self.model = (
            AutoModel.from_pretrained(
                src, trust_remote_code=True, attn_implementation="flash_attention_2", dtype=torch.bfloat16
            )
            .to(device)
            .to(torch.bfloat16)
            .eval()
        )

    def chunk(self, obs: dict, seed: int) -> list[dict]:
        torch = self.torch
        hist = obs.get("history")
        if not hist:
            raise RuntimeError("XR-1 needs the observation window")
        st = np.zeros((1, len(hist), STATE_DIM), dtype=np.float32)
        st[0, :, :14] = np.stack([state14(o) for o in hist])
        task = str(obs.get("annotation.human.task_description", ""))
        inputs = self.proc.apply_chat_template(
            messages(hist, task),
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            do_resize=False,
            state=st,
            robot_type=ROBOT_TYPE,
        )
        dev, dt = self.model.device, self.model.dtype
        data = {
            k: (v.to(device=dev, dtype=dt) if v.is_floating_point() else v.to(dev))
            if isinstance(v, torch.Tensor)
            else v
            for k, v in dict(inputs).items()
        }
        data["task_id"] = ROBOT_TYPE  # as in the evaluator's request
        torch.manual_seed(int(seed))
        with torch.no_grad():
            out = self.model(**data).actions.cpu()
        a = self.proc.decode_action(out, robot_type=ROBOT_TYPE)[0, :, :ACTION_DIM].float().numpy()
        if len(a) < N_ACTIONS:
            raise RuntimeError(f"XR-1 returned {len(a)} actions, fewer than {N_ACTIONS}")
        return [
            {k: np.asarray(a[t, i:j], dtype=np.float32) for k, (i, j) in ACTION_SLICES.items()}
            for t in range(N_ACTIONS)
        ]
