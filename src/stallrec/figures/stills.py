"""Render the stills of Figures 1 and 5, and measure what the figures plot, from the states logged by
stallrec/sim/film.py -> assets/stills. Needs MuJoCo, but no policy.

  python -m stallrec.figures.stills [PreSoakPan_051 ...]"""

from __future__ import annotations

import json
import sys

import numpy as np
from PIL import Image

from ..config import OUTPUTS, ROOT

STILLS, FILM = ROOT / "assets/stills", OUTPUTS / "film"
SIZE = (720, 960)  # rows, columns
HAND = "gripper0_right_"
# camera: look-at point, distance, azimuth, elevation; gap: the distance that is plotted, between two bodies
SCENES = {
    "PreSoakPan_051": {
        "camera": ((2.76, -2.13, 1.0), 1.55, 100, -36),
        "gap": (HAND, "sink_island_group_handle"),
        "robot_views_at": 1000,
        "stills": {
            "original": (450, 1000),
            "home": (1060, 1124, 1200, 1296, 1319),
            "requery": (1060, 1200, 1319, 2400),
            "continue": (1060, 1200, 1319, 2400),
        },
    },
    "LoadDishwasher_018": {
        "camera": ((2.05, -0.62, 0.86), 2.15, 62, -26),
        "gap": (HAND, "dish0_main"),
        "stills": {"original": (420, 913), "home": (926, 1146), "requery": (1120, 1300)},
    },
    "ScrubCuttingBoard_045": {
        "camera": ((5.38, -1.42, 1.0), 1.75, 62, -24),
        "gap": ("sponge_main", "cutting_board_main"),
        "stills": {"original": (300, 870, 966), "home": (964, 1200), "requery": (1127,)},
    },
}


def project(scene, points) -> np.ndarray:
    """World points -> pixels of the last rendered scene."""
    a, b = scene.camera[0], scene.camera[1]
    eye = (np.array(a.pos) + np.array(b.pos)) / 2
    forward, up = np.array(a.forward), np.array(a.up)
    v = np.asarray(points) - eye
    depth = v @ forward
    scale = SIZE[0] / 2 / (a.frustum_top / a.frustum_near)
    return np.stack(
        [SIZE[1] / 2 + scale * (v @ np.cross(forward, up)) / depth, SIZE[0] / 2 - scale * (v @ up) / depth], -1
    )


def collision_geoms(m, body: str) -> list[int]:
    """Collision geoms of a body; for the hand, those of its fingers."""
    import mujoco

    def name(g):
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""

    solid = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    if body == HAND:
        return [g for g in solid if name(g).startswith(HAND) and "finger" in name(g)]
    return [g for g in solid if name(g) == body]


def render(name: str) -> None:
    import mujoco

    cfg = SCENES[name]
    m = mujoco.MjModel.from_binary_path(str(FILM / f"{name}.mjb"))
    m.vis.global_.offheight, m.vis.global_.offwidth = SIZE
    m.vis.quality.shadowsize, m.vis.quality.offsamples = 4096, 8
    d, renderer, camera, option = mujoco.MjData(m), mujoco.Renderer(m, *SIZE), mujoco.MjvCamera(), mujoco.MjvOption()
    option.geomgroup[:], option.sitegroup[:] = [0, 1, 1, 0, 0, 0], 0
    camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = cfg["camera"]
    a, b = (collision_geoms(m, body) for body in cfg["gap"])
    out = {}
    for arm, steps in cfg["stills"].items():
        with np.load(FILM / f"{name}__{arm}.npz") as z:
            log = {k: z[k] for k in z.files}
        record = json.loads((FILM / f"{name}__{arm}.json").read_text())
        hand, gap, end = [], [], len(log["qpos"]) - 1
        for t, q in enumerate(log["qpos"]):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            hand.append(d.site(f"{HAND}grip_site").xpos.copy())
            if t % 4 == 0 or t == end:
                distance = min(mujoco.mj_geomDistance(m, d, i, j, 3.0, None) for i in a for j in b)
                gap.append((t, round(100 * max(0.0, distance), 2)))
        for t in steps:
            t = min(t, end)
            k = int(np.searchsorted(log["rgba_t"], t, side="right")) - 1
            m.geom_rgba[:], m.site_rgba[:] = log["geom_rgba"][k], log["site_rgba"][k]
            d.qpos[:], d.qvel[:] = log["qpos"][t], log["qvel"][t]
            mujoco.mj_forward(m, d)
            renderer.update_scene(d, camera=camera, scene_option=option)
            Image.fromarray(renderer.render()).save(STILLS / f"{name}__{arm}_{t:04d}.jpg", quality=93)
            if arm == "original" and t == cfg.get("robot_views_at"):
                for view in ("agentview_left", "agentview_right", "eye_in_hand"):
                    renderer.update_scene(d, camera=f"robot0_{view}", scene_option=option)
                    image = Image.fromarray(renderer.render()[:, 120:840]).resize((360, 360), Image.LANCZOS)
                    image.save(STILLS / f"{name}__{view}_{t:04d}.jpg", quality=93)
        renderer.update_scene(d, camera=camera, scene_option=option)
        out[arm] = {
            "gap": gap,
            "xy": np.round(project(renderer.scene, np.array(hand)), 1).tolist(),
            "grip": (log["grip"] > 0.5).astype(int).tolist(),
            "target_xy": np.round(project(renderer.scene, d.geom_xpos[b].mean(0)[None])[0], 1).tolist(),
            "success": record["success"],
            "end": end,
            "returns": [{"t": r["t"], "steps": r["steps"]} for r in record["recoveries"] if "steps" in r]
            if "recoveries" in record
            else [],
        }
    (STILLS / f"{name}.json").write_text(json.dumps(out, separators=(",", ":")))
    print(name, {arm: (v["end"], v["success"]) for arm, v in out.items()}, flush=True)


if __name__ == "__main__":
    for scene in sys.argv[1:] or SCENES:
        render(scene)
