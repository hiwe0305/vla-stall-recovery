"""data/runs -> the published data set: Parquet tables, the records themselves, card and checksums.

pip install -e ".[data]" && python scripts/pack_data.py [OUT, default dist/data]"""

import gzip
import hashlib
import sys
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from stallrec import export
from stallrec.config import DATA, ROOT, runs

REPOSITORY = "https://github.com/hiwe0305/vla-stall-recovery"


def plain(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """No user name and no dates, so that the same records give the same archive."""
    info.uid = info.gid = info.mtime = 0
    info.uname = info.gname = ""
    return info


def write(table: pa.Table, path: Path) -> None:
    if table.num_rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path, compression="zstd", write_page_index=True)


def write_trajectories(run, path: Path) -> None:
    """In groups of 20 episodes: an episode has up to 0.6 MB of states."""
    path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(run.episodes_dir.glob("*/[0-9][0-9][0-9].json"))
    options = {"compression": "zstd", "write_page_index": True, "use_dictionary": ["run", "policy", "task", "task_set"]}
    options["use_byte_stream_split"] = [f"{c}.list.element.list.element" for c in ("qpos", "qvel")]
    with pq.ParquetWriter(path, export.TRAJECTORIES, **options) as out:
        for i in range(0, len(files), 20):
            rows = pa.concat_tables([export.trajectory(run, f) for f in files[i : i + 20]])
            out.write_table(rows.combine_chunks(), row_group_size=20)


def write_raw(run, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.open("wb") as raw,
        gzip.GzipFile("", "wb", mtime=0, fileobj=raw) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for file in sorted(p for p in run.dir.rglob("*") if p.is_file()):
            tar.add(file, f"runs/{file.relative_to(DATA / 'runs')}", filter=plain)


def card() -> str:
    """data/README.md with the settings of the data set; its images come from the code repository."""
    text = (ROOT / "data/README.md").read_text().replace("](../", f"]({REPOSITORY}/raw/main/")
    return f"---\n{(ROOT / 'data/card.yaml').read_text()}---\n\n{text}"


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist/data"
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    for run in runs().values():
        write(export.rollouts(run), out / f"rollouts/{run.name}.parquet")
        write(export.rollouts(run, ("timed",)), out / f"perfect_timing/{run.name}.parquet")
        if not run.episodes_of:
            write(export.episodes(run), out / f"episodes/{run.name}.parquet")
            write_trajectories(run, out / f"trajectories/{run.name}.parquet")
        write_raw(run, out / f"raw/{run.name}.tar.gz")
        print(run.name, flush=True)
    (out / "README.md").write_text(card())
    raw = sorted((out / "raw").glob("*.tar.gz"))
    sums = (f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in raw)
    (out / "raw/SHA256SUMS").write_text("".join(sums))


if __name__ == "__main__":
    main()
