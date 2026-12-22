"""The stall of Figure 1 continued in three ways, as a moving image -> assets/stall.gif. Draws the states
logged by stallrec/sim/film.py; needs MuJoCo and ffmpeg, but no policy.

  python -m stallrec.figures.animation"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from ..config import ROOT
from .stills import FILM, HAND, SCENES, SIZE, project
from .style import BAND, CONTINUE, GOOD, HOME, INK, INK2, REQUERY

NAME, ALARM = "PreSoakPan_051", 1000
ARMS = {
    "continue": ("Continue", "\uf04b", CONTINUE),
    "requery": ("Re-query", "\uf2f9", REQUERY),
    "home": ("Home", "\uf015", HOME),
}
# steps shown: slowly until Home is done, then fast to the step limit
STEPS = [ALARM] * 8 + [*range(ALARM, 1320, 5), 1319] + [*range(1340, 2400, 30)] + [2400] * 24
FAST, TRAIL, FPS = 1320, 60, 12
PANEL, TOP, BOTTOM, GAP = (396, 297), 40, 34, 6  # pixels
CROSS, CHECK, BAD = "\uf00d", "\uf00c", "#b3261e"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    family = font_manager.FontProperties(
        family=["Liberation Sans", "Arial", "DejaVu Sans"], weight=700 if bold else 400
    )
    return ImageFont.truetype(font_manager.findfont(family), size)


def icon(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(ROOT / "assets/fonts/fa-solid-900.ttf"), size)


def scenes() -> dict[str, dict[int, Image.Image]]:
    """arm -> step -> the rendered scene, with the path of the hand and a ring around the tap handle."""
    import mujoco

    cfg = SCENES[NAME]
    m = mujoco.MjModel.from_binary_path(str(FILM / f"{NAME}.mjb"))
    m.vis.global_.offheight, m.vis.global_.offwidth = SIZE
    m.vis.quality.shadowsize, m.vis.quality.offsamples = 4096, 8
    d, renderer, camera, option = mujoco.MjData(m), mujoco.Renderer(m, *SIZE), mujoco.MjvCamera(), mujoco.MjvOption()
    option.geomgroup[:], option.sitegroup[:] = [0, 1, 1, 0, 0, 0], 0
    camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = cfg["camera"]
    out = {}
    for arm, (_, _, colour) in ARMS.items():
        with np.load(FILM / f"{NAME}__{arm}.npz") as z:
            log = {k: z[k] for k in ("qpos", "qvel", "rgba_t", "geom_rgba", "site_rgba")}
        end, out[arm] = len(log["qpos"]) - 1, {}
        hand = {}
        for t in range(ALARM, end + 1):
            d.qpos[:] = log["qpos"][t]
            mujoco.mj_kinematics(m, d)
            hand[t] = d.site(f"{HAND}grip_site").xpos.copy()
        for t in sorted({min(t, end) for t in STEPS}):
            k = int(np.searchsorted(log["rgba_t"], t, side="right")) - 1
            m.geom_rgba[:], m.site_rgba[:] = log["geom_rgba"][k], log["site_rgba"][k]
            d.qpos[:], d.qvel[:] = log["qpos"][t], log["qvel"][t]
            mujoco.mj_forward(m, d)
            renderer.update_scene(d, camera=camera, scene_option=option)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            tap = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == cfg["gap"][1]]
            x, y = project(renderer.scene, d.geom_xpos[tap].mean(0)[None])[0]
            for r, c in ((40, "white"), (36, INK), (33, "white")):
                draw.ellipse((x - r, y - r, x + r, y + r), outline=c, width=4)
            path = [tuple(p) for p in project(renderer.scene, [hand[s] for s in range(max(ALARM, t - TRAIL), t + 1)])]
            if len(path) > 1:
                draw.line(path, fill="white", width=15, joint="curve")
                draw.line(path, fill=colour, width=9, joint="curve")
            out[arm][t] = image.resize(PANEL, Image.LANCZOS)
    return out


def frame(images: dict, step: int, returned: int) -> Image.Image:
    w, h = PANEL
    canvas = Image.new("RGB", (3 * w + 2 * GAP, TOP + h + BOTTOM), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (arm, (label, glyph, colour)) in enumerate(ARMS.items()):
        x, end = i * (w + GAP), max(images[arm])
        draw.rectangle((x, 0, x + w - 1, TOP - 1), fill=colour)
        draw.text((x + 14, TOP / 2), glyph, "white", icon(18), anchor="lm")
        draw.text((x + 44, TOP / 2), label, "white", font(20, True), anchor="lm")
        canvas.paste(images[arm][min(step, end)], (x, TOP))
        draw.rectangle((x, TOP + h, x + w - 1, TOP + h + BOTTOM - 1), fill=BAND)
        y, now = TOP + h + BOTTOM / 2, min(step, end)
        done = step >= end
        if done and arm == "home":
            mark, text, ink = CHECK, "tap on, task done", GOOD
        elif done:
            mark, text, ink = CROSS, "tap still off at the step limit", BAD
        elif step == ALARM:
            mark, text, ink = "\uf0f3", "stall alarm", BAD
        elif arm == "home" and step <= returned:
            mark, text, ink = "", "driving home", INK
        else:
            mark, text, ink = "", "policy acts", INK2
        if mark:
            draw.text((x + 14, y), mark, ink, icon(16), anchor="lm")
        draw.text((x + (38 if mark else 14), y), text, ink, font(17, bool(mark)), anchor="lm")
        speed = "  (fast)" if step > FAST and not done else ""
        draw.text((x + w - 14, y), f"step {now:,}{speed}", INK2, font(16), anchor="rm")
    return canvas


def main() -> None:
    images = scenes()
    returned = json.loads((FILM / f"{NAME}__home.json").read_text())["recoveries"][0]
    out = ROOT / "assets/stall.gif"
    with tempfile.TemporaryDirectory() as tmp:
        for i, step in enumerate(STEPS):
            frame(images, step, returned["t"] + returned["steps"]).save(Path(tmp) / f"{i:03d}.png")
        palette = (
            "split[a][b];[a]palettegen=max_colors=160:stats_mode=full[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
        )
        command = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/%03d.png"]
        subprocess.run([*command, "-filter_complex", palette, str(out)], check=True)
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
