"""Videos of the policy's own camera images (left | right | wrist), for looking at rollouts and for
finding rendering failures (render_check.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .episode import CAMERAS, Episode

CONTROL_HZ = 20


class Recorder:
    def __init__(self, enabled: bool = True, every: int = 4, scale: int = 2):
        self.enabled, self.every, self.scale = enabled, every, scale
        self.frames: list[np.ndarray] = []

    def __call__(self, ep: Episode) -> None:
        if self.enabled and ep.t % self.every == 0:
            images = [np.asarray(ep.obs[f"video.{c}"])[:: self.scale, :: self.scale] for c in CAMERAS]
            self.frames.append(np.concatenate(images, 1))

    def save(self, path: Path) -> None:
        if not self.frames:
            return
        import av

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.mp4")
        with av.open(str(tmp), "w") as out:
            stream = out.add_stream("libx264", rate=max(1, round(CONTROL_HZ / self.every)))
            stream.height, stream.width = self.frames[0].shape[:2]
            stream.pix_fmt, stream.options = "yuv420p", {"crf": "26", "preset": "veryfast"}
            for f in self.frames:
                out.mux(stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")))
            out.mux(stream.encode())
        tmp.replace(path)
