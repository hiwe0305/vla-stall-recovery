"""data/runs -> the files of the data archive: one <run>.tar.gz per run, a table of all rollouts and
checksums.   python scripts/pack_data.py [OUT, default dist/data]"""

import csv
import gzip
import hashlib
import shutil
import sys
import tarfile
from pathlib import Path

from stallrec.config import DATA, ROOT, runs
from stallrec.records import load_rollouts

COLUMNS = (
    "run",
    "study",
    "task",
    "episode",
    "arm",
    "j",
    "alarm",
    "start",
    "original_success",
    "success",
    "end_step",
    "n_recoveries",
    "completed_stages",
    "policy_seed",
    "replay_ok",
    "excluded",
)


def plain(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """No user name and no dates, so that the same records give the same archive."""
    info.uid = info.gid = info.mtime = 0
    info.uname = info.gname = ""
    return info


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist/data"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "rollouts.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
        table.writeheader()
        for run in runs().values():
            for study in ("rollouts", "timed", "first_replay"):
                table.writerows({**r, "run": run.name, "study": study} for r in load_rollouts(run, study))
    for run in runs().values():
        with (
            (out / f"{run.name}.tar.gz").open("wb") as raw,
            gzip.GzipFile("", "wb", mtime=0, fileobj=raw) as gz,
            tarfile.open(fileobj=gz, mode="w") as tar,
        ):
            for path in sorted(p for p in run.dir.rglob("*") if p.is_file()):
                tar.add(path, f"runs/{path.relative_to(DATA / 'runs')}", filter=plain)
        print(run.name, f"{(out / f'{run.name}.tar.gz').stat().st_size / 1e6:.1f} MB", flush=True)
    shutil.copy(ROOT / "data/README.md", out / "README.md")
    files = sorted(p for p in out.iterdir() if p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files))


if __name__ == "__main__":
    main()
