# When does sending a stalled robot home help?

Code of the paper *When Does Sending a Stalled Robot Home Help? A Paired Audit of Training-Free Recovery for
Vision-Language-Action Policies*.

Robots controlled by vision-language-action (VLA) policies often stall partway through a long task. A common fix
detects the stall, moves the arm back to an earlier pose and lets the policy try again. The policy is then also queried
afresh, so it is unclear whether the move itself helps. We separate the two in the RoboCasa365 simulator. From the same
stalled state, the robot either

* **continues** as if nothing had happened,
* **re-queries** the policy in place, or
* goes **home** first and then queries the policy.

| 1,055 stall alarms, ten runs, four policies | Home − Re-query (percentage points, 95% CI) |
|---|---|
| all alarms | +1.9 (0.1 to 3.8) |
| without PreSoakPan, the one task in which GR00T gains | −0.4 (−2.3 to 1.5) |

The repository holds the code that collected the rollouts, the analysis, and the figures. The 16,000 stored rollouts are
on Hugging Face: [hiwe0305/vla-stall-recovery](https://huggingface.co/datasets/hiwe0305/vla-stall-recovery), as tables and as
the original records ([description](data/README.md)).

## Reproduce the results (no GPU, no simulator)

```bash
pip install -e ".[figures,dev]"
scripts/download_data.sh             # 410 MB unpacked, into data/runs
python -m stallrec.analysis.results  # every number of the paper    -> results/results.json   (10 s)
python -m stallrec.analysis.tables   # Tables 1 to 5                -> results/tables.md
python -m stallrec.figures           # Figures 1 to 5               -> results/figures/
pytest                               # about 2 min
```

[results/tables.md](results/tables.md) shows the output. The tests check that the stored rollouts are the planned ones
and that the analysis gives exactly the stored results.

## Collect new rollouts

This needs a GPU with 24 GB, the simulator and the published checkpoints: [docs/SIMULATION.md](docs/SIMULATION.md).

```bash
scripts/setup_simulator.sh
scripts/download_checkpoints.sh gr00t_10p
scripts/collect.sh gr00t_10p
```

## Contents

| | |
|---|---|
| `configs/runs.toml` | the runs: policy, tasks, episodes, alarm, arms |
| `configs/protocol.toml` | the settings that all runs share |
| `configs/plans/` | the [dated plans](configs/plans/README.md): decision rules written before each run, with a log of changes and results |
| `configs/seeds/`, `configs/items/` | seeds of every episode; lists of rollouts for the two studies on a subset |
| `src/stallrec/alarms.py`, `plans.py` | the two stall alarms; which rollouts a run consists of |
| `src/stallrec/sim/` | exact replay to a stall, the return motions, the rollouts |
| `src/stallrec/policies/` | policy server, and one adapter per policy |
| `src/stallrec/analysis/`, `figures/` | statistics, tables and figures |
| `src/stallrec/export.py`, `scripts/pack_data.py` | the published data set, from the records |
| `scripts/` | installation, collection, download of the data |
| `tests/` | tests; the logic of the rollouts runs on a small fake simulator |

To audit **another policy**, add an adapter with a `chunk(obs, seed)` method to `src/stallrec/policies/`, its properties
to `policies/spec.py`, and a run to `configs/runs.toml`. To test **another recovery**, add its target or motion to
`Watch.target` and `run_recovery` in `src/stallrec/sim/rollouts.py`, and compare it with `requery`.

## What was checked

* The code was reorganized after the data were collected. On the fake simulator, it gives the same records as the original
  collection code in every configuration of policy, alarm and step limit that we compared (`tests/golden.json` keeps the
  outcomes). It has **not** been used for a full collection with the real simulator. `python -m stallrec.sim.check_restore`
  is a quick test of an installation against a stored rollout.
* The simulator repeats a stored episode bit by bit only on similar hardware and with the same library versions. With the
  original seed, between 45% and 77% of the GR00T rollouts repeated the original actions (`repeatability` in
  `results/results.json`).
* Part of the first run (`gr00t_full`) was collected with an earlier version of the replay; see
  [data/README.md](data/README.md#two-versions-of-the-replay).

## Citation and licences

See [CITATION.cff](CITATION.cff). The code is under the [MIT licence](LICENSE), the records under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The stills in `assets/stills` show RoboCasa365 scenes; the icon
fonts have their own [licences](assets/fonts/README.md). The simulator, the policies and their weights are not included and
have their own licences.
