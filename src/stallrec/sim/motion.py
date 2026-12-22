"""Scripted motions: the return to an earlier robot pose, the lift, and placing the robot."""

from __future__ import annotations

import numpy as np

from .episode import Episode

GRIPPER, POSITION, ROTATION = "action.gripper_close", "action.end_effector_position", "action.end_effector_rotation"
BASE, BASE_MODE = "action.base_motion", "action.control_mode"
ROBOT_BODIES = ("robot0_", "mobilebase0_", "gripper0_")


def still(like: dict) -> dict:
    """An action that moves nothing and keeps the gripper command of `like`."""
    a = {k: np.zeros_like(np.asarray(v)) for k, v in like.items()}
    a[GRIPPER] = np.asarray(like[GRIPPER])
    return a


# ------------------------------------------------------------------------------ controller state


def _arm(ep: Episode):
    return ep.native.robots[0].composite_controller.part_controllers["right"]


def sync_controllers(ep: Episode) -> None:
    """After the joints were set, bring robosuite's controllers to the new pose. The arm controller
    reads its goals in the base frame, which it refreshes only after a goal is set, and may add an
    action to its previous goal: both would still belong to the old pose. The base controller keeps
    the frame of the episode start, the gripper its command."""
    cc = ep.native.robots[0].composite_controller
    cc.update_state()
    for name, ctrl in cc.part_controllers.items():
        if name in cc.grippers or name == "base":
            continue
        ctrl.update(force=True)
        if name in cc.arms:
            if ctrl.input_ref_frame == "base":
                ctrl.goal_pos = ctrl.world_to_origin_frame(ctrl.ref_pos)
                ctrl.goal_ori = ctrl.goal_origin_to_eef_pose()[:3, :3]
            else:
                ctrl.goal_pos, ctrl.goal_ori = np.array(ctrl.ref_pos), np.array(ctrl.ref_ori_mat)
        elif hasattr(ctrl, "goal_qpos"):
            ctrl.goal_qpos = np.array(ctrl.joint_pos)


def hand_pose(ep: Episode) -> tuple[np.ndarray, np.ndarray]:
    """Position and rotation of the hand in the frame the arm's actions are read in."""
    ep.native.robots[0].composite_controller.update_state()
    ctrl = _arm(ep)
    ctrl.update(force=True)
    return (
        np.array(ctrl.world_to_origin_frame(ctrl.ref_pos)),
        np.asarray(ctrl.origin_ori).T @ np.asarray(ctrl.ref_ori_mat),
    )


def hand_pose_at(ep: Episode, q_robot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The hand pose if base, torso and arm were at q_robot; the simulator state is kept."""
    import mujoco

    m, d = ep.native.sim.model._model, ep.native.sim.data._data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    saved = np.empty(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, saved, spec)
    d.qpos[:11] = q_robot[:11]
    mujoco.mj_forward(m, d)
    pose = hand_pose(ep)
    mujoco.mj_setState(m, d, saved, spec)
    mujoco.mj_forward(m, d)
    sync_controllers(ep)
    return pose


# ------------------------------------------------------------------------------------ returning


class Return:
    """Drive the robot to the configuration q_target through its own controllers, closed loop.
    qpos: base x, y, yaw (0-2), torso (3), arm (4-10). Every step counts against the step limit."""

    def __init__(self, ep: Episode, q_target: np.ndarray, last_action: dict, cfg: dict):
        self.ep, self.target, self.cfg = ep, np.asarray(q_target, float), cfg
        self.zero = still(last_action)
        self.arm = _arm(ep)
        self.default_posture = np.array(self.arm.initial_joint)
        self.steps, self.won = 0, False
        self.info: dict = {}

    @property
    def q(self) -> np.ndarray:
        return self.ep.native.sim.data.qpos

    def step(self, action: dict) -> None:
        won = self.ep.script_step(action)
        if won is not None:
            self.won, self.steps = won or self.won, self.steps + 1

    def drive_base(self) -> None:
        g = self.cfg
        self.info["base_err0_m"] = float(np.linalg.norm(self.target[:2] - self.q[:2]))
        for _ in range(g["base_steps"]):
            err = self.target[:2] - self.q[:2]
            dyaw = (self.target[2] - self.q[2] + np.pi) % (2 * np.pi) - np.pi
            if np.linalg.norm(err) < g["base_tol_m"] and abs(dyaw) < g["yaw_tol"]:
                break
            c, s = np.cos(self.q[2]), np.sin(self.q[2])  # commands are in the current base frame
            v = g["base_gain"] * np.array([c * err[0] + s * err[1], -s * err[0] + c * err[1]])
            n = np.linalg.norm(v)
            if np.linalg.norm(err) >= g["base_tol_m"] and n > 0:
                v *= np.clip(n, g["base_vmin"], g["base_vmax"]) / n
            else:
                v[:] = 0.0
            w = g["base_gain"] * dyaw
            w = np.sign(w) * np.clip(abs(w), g["base_vmin"], g["yaw_vmax"]) if abs(dyaw) >= g["yaw_tol"] else 0.0
            a = dict(self.zero)
            a[BASE_MODE] = np.ones_like(self.zero[BASE_MODE])
            a[BASE] = np.zeros_like(self.zero[BASE])
            a[BASE][:2], a[BASE][2] = v, w
            self.step(a)
        self.info["base_steps"] = self.steps
        self.info["base_err_m"] = float(np.linalg.norm(self.target[:2] - self.q[:2]))

    def move_hand(self, position, rotation, torso: float, tol: float, rot_tol: float, budget: int) -> None:
        """Move the hand toward a pose until it is within tolerance or the budget is spent."""
        from scipy.spatial.transform import Rotation

        for _ in range(max(0, budget)):
            p, r = hand_pose(self.ep)
            turn = Rotation.from_matrix(rotation @ r.T).as_rotvec()
            lift = torso - self.q[3]
            if np.linalg.norm(position - p) < tol and np.linalg.norm(turn) < rot_tol and abs(lift) < 0.01:
                break
            a, full = dict(self.zero), self.cfg["max_delta"]
            a[POSITION] = np.clip((position - p) / 0.05, -1, 1) * full
            a[ROTATION] = np.clip(turn / 0.5, -1, 1) * full
            a[BASE] = np.zeros_like(self.zero[BASE])
            a[BASE][3] = np.clip(lift / 0.01, -1, 1) * full
            self.step(a)

    def lift_then(self, rotation, *positions) -> None:
        """Lift the hand out of the scene, then visit positions; a third of the arm's budget each.
        The hand turns to its final orientation on the way, and the redundant arm toward the
        posture of the target."""
        g = self.cfg
        self.arm.initial_joint = np.array(self.target[4:11])
        start, _ = hand_pose(self.ep)
        for position, tol in ((start + np.array([0.0, 0.0, g["retreat_z"]]), 0.02), *positions):
            self.move_hand(position, rotation, self.target[3], tol, g["rot_tol"], g["arm_steps"] // 3)

    def settle(self) -> None:
        """Hold the hand while the elbow follows the target posture, then stand still. The policy
        always runs with the default posture, so that is put back."""
        for _ in range(self.cfg["posture_steps"]):
            if np.linalg.norm(self.q[4:11] - self.target[4:11]) < 0.05:
                break
            self.step(self.zero)
        self.arm.initial_joint = self.default_posture
        for _ in range(self.cfg["settle_steps"]):
            self.step(self.zero)

    def finish(self, position, rotation) -> dict:
        """Remaining error to the target pose of the hand."""
        from scipy.spatial.transform import Rotation

        p, r = hand_pose(self.ep)
        self.info.update(
            steps=self.steps,
            pos_err_m=float(np.linalg.norm(position - p)),
            rot_err=float(np.linalg.norm(Rotation.from_matrix(rotation @ r.T).as_rotvec())),
            arm_q_err=float(np.linalg.norm(self.q[4:11] - self.target[4:11])),
            won_during=self.won,
        )
        self.ep.refresh()
        return self.info


def return_to(ep: Episode, q_target: np.ndarray, last_action: dict, cfg: dict) -> dict:
    """The return of the arms Home, lookback, last_grip_change and stage_start: base, lift, above
    the target pose, down to it."""
    move = Return(ep, q_target, last_action, cfg)
    move.drive_base()
    # once, before the arm moves: hand_pose_at also resets the goals of the controllers
    position, rotation = hand_pose_at(ep, move.target)
    above = position + np.array([0.0, 0.0, cfg["retreat_z"]])
    move.lift_then(rotation, (above, 0.02), (position, cfg["pos_tol_m"]))
    move.settle()
    return move.finish(position, rotation)


def return_by_joints(ep: Episode, q_target: np.ndarray, last_action: dict, cfg: dict) -> dict:
    """The return of the arm home_jointpath: base, lift, then along a straight line in the space of
    the joints. Each waypoint is the hand pose of a configuration on that line."""
    move = Return(ep, q_target, last_action, cfg)
    move.drive_base()
    _, rotation = hand_pose_at(ep, move.target)
    move.lift_then(rotation)
    move.arm.initial_joint = move.default_posture
    path, before = joint_line(move.q, move.target, cfg["path_dq"]), move.steps
    move.info["n_waypoints"] = len(path)
    for i, w in enumerate(path):
        last = i == len(path) - 1
        q = np.array(move.target)
        q[3:11] = w
        position, rotation = hand_pose_at(ep, q)
        move.arm.initial_joint = np.array(w[1:])
        left = cfg["path_steps"] - (move.steps - before)
        move.move_hand(
            position,
            rotation,
            w[0],
            cfg["pos_tol_m"] if last else cfg["wp_tol_m"],
            cfg["rot_tol"] if last else 3 * cfg["rot_tol"],
            left if last else min(cfg["wp_steps"], left),
        )
    move.settle()
    return move.finish(*hand_pose_at(ep, move.target))


def joint_line(q_now: np.ndarray, q_target: np.ndarray, step: float) -> list[np.ndarray]:
    """Torso and arm waypoints from q_now to q_target, at most `step` rad apart per joint."""
    a, b = np.asarray(q_now[3:11], float), np.asarray(q_target[3:11], float)
    n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
    return [a + (b - a) * (i / n) for i in range(1, n + 1)]


# ------------------------------------------------------------------------- lifting and placing


def lift(ep: Episode, last_action: dict, cfg: dict) -> bool:
    """Raise the hand for a few steps, then stand still."""
    stay = still(last_action)
    up = dict(stay)
    up[POSITION] = np.array([0.0, 0.0, cfg["z"]], dtype=np.asarray(last_action[POSITION]).dtype)
    won, n = False, cfg["steps"] + cfg["settle_steps"]
    for i in range(n):
        if ep.limit is not None and ep.t >= ep.limit:
            break
        won = ep.step(up if i < cfg["steps"] else stay, render=i == n - 1) or won
    return won


def place(ep: Episode, q_target: np.ndarray) -> float:
    """Set the joints of base, torso and arm (not the fingers) and stop them; everything else stays.
    Returns how deep the robot overlaps the scene, in metres."""
    import mujoco

    m, d = ep.native.sim.model._model, ep.native.sim.data._data
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if name.startswith(("robot0_", "mobilebase0_")) and m.jnt_type[j] in (2, 3):  # slide, hinge
            d.qpos[m.jnt_qposadr[j]] = q_target[m.jnt_qposadr[j]]
            d.qvel[m.jnt_dofadr[j]] = 0.0
    ep.native.sim.forward()
    sync_controllers(ep)
    depth = penetration(m, d)
    ep.refresh()
    return depth


def penetration(m, d) -> float:
    """Deepest contact between a part of the robot and anything else (m)."""
    import mujoco

    def robot(geom):
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[geom]) or ""
        return body.startswith(ROBOT_BODIES)

    contacts = (d.contact[i] for i in range(d.ncon))
    return max([0.0, *(-float(c.dist) for c in contacts if robot(c.geom1) != robot(c.geom2))])
