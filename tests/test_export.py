"""The published tables hold the same values as the records."""

import json
import math
from collections import Counter

import numpy as np
import pytest
from conftest import needs_data

pa = pytest.importorskip("pyarrow")

from stallrec import export  # noqa: E402
from stallrec.config import get_run, runs  # noqa: E402
from stallrec.records import load_rollouts, read_json, valid  # noqa: E402

pytestmark = needs_data


def same(stored, exported) -> bool:
    """A field that a record does not have is null in the table."""
    if isinstance(stored, dict):
        return all(same(v, exported[k]) for k, v in stored.items()) and all(
            v is None for k, v in exported.items() if k not in stored
        )
    if isinstance(stored, list):
        return len(stored) == len(exported) and all(map(same, stored, exported))
    return stored == exported or (isinstance(stored, float) and math.isnan(stored) and math.isnan(exported))


@pytest.mark.parametrize("name", list(runs()))
def test_rollouts(name):
    run = get_run(name)
    for studies in (("rollouts", "first_replay"), ("timed",)):
        table = {
            (r.get("study", "timed"), r["task"], r["episode"], r["arm"], r["j"]): r
            for r in export.rollouts(run, studies).to_pylist()
        }
        files = [(s, f) for s in studies for d in (s, f"excluded/{s}") for f in (run.dir / d).glob("*/*.json")]
        assert len(table) == len(files)
        for study, f in files:
            stored = read_json(f)
            row = table[study, stored["task"], stored["episode"], stored["arm"], stored["j"]]
            assert row["valid"] == (valid(stored) and "excluded" not in f.parts)
            assert row["valid"] == (row["exclusion_reason"] is None) == (row["success"] is not None)
            skip = {"excluded"} | (set() if row["valid"] else {"success", "success_step"})
            assert all(same(v, row[k]) for k, v in stored.items() if k not in skip), f


def test_valid_rows_are_the_ones_analysed():
    run = get_run("gr00t_full")
    rows = export.rollouts(run, ("timed",)).to_pylist()
    assert sum(r["valid"] for r in rows) == sum(map(valid, load_rollouts(run, "timed")))
    assert Counter(r["exclusion_reason"] for r in rows if not r["valid"]) == {"pose_overlap": 42, "camera_failure": 3}


@pytest.mark.parametrize("name", [r.name for r in runs().values() if not r.episodes_of])
def test_episodes_and_trajectories(name):
    run = get_run(name)
    files = sorted(run.episodes_dir.glob("*/[0-9][0-9][0-9].json"))
    for f, row in zip(files, export.episodes(run).to_pylist(), strict=True):
        assert all(same(v, row[k]) for k, v in read_json(f).items()), f
        assert json.loads(row["scene_json"]) == read_json(f.with_suffix(".meta.json"))
    for f in files[:: max(1, len(files) // 5)]:
        row = export.trajectory(run, f).to_pylist()[0]
        with np.load(f.with_suffix(".npz")) as z:
            for i, key in enumerate(z["act_keys"]):
                assert np.array_equal(np.float32(row[key]).reshape(z[f"act{i}"].shape), z[f"act{i}"])
            assert all(
                np.array_equal(row[k], z[a]) for k, a in (("state_step", "ckpt_t"), ("qpos", "qpos"), ("qvel", "qvel"))
            )
