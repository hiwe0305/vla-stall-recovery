"""The parts of the policy adapters that need no weights: order and size of states and actions."""

import numpy as np
import pytest

from stallrec.policies import pi05, reki, xr1

SIZES = {
    "state.base_position": 3,
    "state.base_rotation": 4,
    "state.end_effector_position_relative": 3,
    "state.end_effector_rotation_relative": 4,
    "state.gripper_qpos": 2,
}
ACTIONS = {
    "action.end_effector_position": 3,
    "action.end_effector_rotation": 3,
    "action.gripper_close": 1,
    "action.base_motion": 4,
    "action.control_mode": 1,
}


@pytest.fixture
def obs():
    out = {f"video.{c}": np.zeros((8, 8, 3), np.uint8) for c in pi05.CAMERAS}
    start = 0
    for key, n in SIZES.items():
        out[key] = np.arange(start, start + n, dtype=np.float32)
        start += n
    return {**out, "annotation.human.task_description": "wash the pan"}


@pytest.mark.parametrize("split", [pi05.split_action, reki.split_action])
def test_actions_cover_the_flat_vector_once(split):
    a = split(np.arange(12))
    assert {k: v.size for k, v in a.items()} == ACTIONS
    assert sorted(np.concatenate(list(a.values()))) == list(range(12))
    assert all(v.dtype == np.float32 for v in a.values())


def test_action_order():
    assert pi05.split_action(np.arange(12))["action.gripper_close"] == [6]
    assert reki.split_action(np.arange(12))["action.base_motion"].tolist() == [0, 1, 2, 3]


def test_reki_state_has_the_base_first(obs):
    images, state, task = reki.inputs(obs)
    assert state.tolist() == list(range(16)) and task == "wash the pan"
    assert set(images) == {"camera_top", "camera_wrist_left", "camera_side_1"}


def test_pi05_state_has_the_hand_first(obs):
    pytest.importorskip("torch")
    batch = pi05.lerobot_batch(obs)
    assert batch["observation.state"][0].tolist() == [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]


def test_xr1_axis_angle(obs):
    half = np.sqrt(0.5)
    assert xr1.axis_angle([0, 0, half, half]) == pytest.approx([0, 0, np.pi / 2])  # quaternion x, y, z, w
    assert xr1.axis_angle([0, 0, -half, -half]) == pytest.approx([0, 0, np.pi / 2])
    assert xr1.axis_angle([0, 0, 0, 1]).tolist() == [0, 0, 0]
    assert xr1.state14(obs).shape == (14,)
