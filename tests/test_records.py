"""The stored records: do they match the plans, and do they give the stored results?"""

import json

import pytest
from conftest import needs_data

from stallrec.config import RESULTS, runs
from stallrec.plans import online_items, timed_items
from stallrec.records import read_json

pytestmark = needs_data
KEYS = ("start", "alarm", "policy_seed", "original_success", "stage", "stage_start", "steps_left")
MISSING = {"gr00t_full_heldout": 10}  # lost with a machine before they could be copied


@pytest.mark.parametrize("name, study", [(n, "rollouts") for n in runs()] + [("gr00t_full", "timed")], ids=lambda v: v)
def test_records_are_the_planned_ones(name, study):
    run = runs()[name]
    items = online_items(run) if study == "rollouts" else timed_items(run)
    planned = {(i["task"], i["episode"], i["arm"], i["j"]): i for i in items}
    stored = {}
    for directory in (run.dir / study, run.dir / "excluded" / study):
        for path in directory.glob("*/*.json"):
            r = read_json(path)
            stored[r["task"], r["episode"], r["arm"], r["j"]] = r
    assert set(stored) <= set(planned) and len(planned) - len(stored) == MISSING.get(name, 0)
    for key, r in stored.items():
        assert all(r[k] == planned[key][k] for k in KEYS if k in r and k in planned[key]), key


def test_results_are_reproduced():
    from stallrec.analysis.results import compute

    assert json.loads(json.dumps(compute())) == json.loads((RESULTS / "results.json").read_text())


def test_tables_are_up_to_date():
    from stallrec.analysis.tables import build

    assert build(json.loads((RESULTS / "results.json").read_text())) == (RESULTS / "tables.md").read_text()
