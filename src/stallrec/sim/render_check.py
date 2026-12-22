"""Find rollouts whose cameras failed: at least one video frame in which all three images are flat or
black. The policy acted on that input, so these rollouts are left out of every analysis.

  python -m stallrec.sim.render_check --run gr00t_10p            list them
  python -m stallrec.sim.render_check --run gr00t_10p --apply    move their records to <run>/excluded

Needs the videos of `collect --video` and the ffmpeg command line tools."""

from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..config import OUTPUTS, get_run
from .episode import CAMERAS

FLAT_STD, BLACK_MAX = 2.0, 12  # of the grey values (0-255) of one camera image


def failed_frames(video: Path) -> int:
    size = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    w, h = (int(x) for x in size.strip().split(",")[:2])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True,
        check=True,
    ).stdout
    n, k = len(raw) // (w * h), len(CAMERAS)
    frames = np.frombuffer(raw, np.uint8)[: n * w * h].reshape(n, h, w)[:, :, : w // k * k]
    images = frames.reshape(n, h, k, w // k).transpose(0, 2, 1, 3).reshape(n, k, -1)
    return int(((images.std(-1) < FLAT_STD) | (images.max(-1) < BLACK_MAX)).all(1).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    run, root = get_run(args.run), OUTPUTS / "videos" / args.run
    videos = sorted(
        v for study in ("rollouts", "timed") for v in (root / study).rglob("*.mp4") if not v.name.endswith(".tmp.mp4")
    )
    with ProcessPoolExecutor(args.jobs) as pool:
        bad = [v for v, n in zip(videos, pool.map(failed_frames, videos, chunksize=8)) if n]
    print(f"{len(bad)} of {len(videos)} videos with a failed frame")
    for v in bad:
        record = run.dir / v.relative_to(root).with_suffix(".json")
        print(" ", record.relative_to(run.dir))
        if args.apply and record.exists():
            target = run.dir / "excluded" / record.relative_to(run.dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            record.replace(target)


if __name__ == "__main__":
    main()
