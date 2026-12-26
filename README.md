<div align="center">

# When Does Sending a Stalled Robot Home Help?

**A paired audit of training-free recovery for vision-language-action policies**

[![tests](https://github.com/hiwe0305/vla-stall-recovery/actions/workflows/tests.yml/badge.svg)](https://github.com/hiwe0305/vla-stall-recovery/actions/workflows/tests.yml)
[![data](https://img.shields.io/badge/%F0%9F%A4%97%20data-17%2C457%20rollouts-ffcc4d)](https://huggingface.co/datasets/hiwe0305/vla-stall-recovery)
[![python](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![code licence](https://img.shields.io/badge/code-MIT-2a78d6)](LICENSE)
[![data licence](https://img.shields.io/badge/data-CC%20BY%204.0-2a78d6)](https://creativecommons.org/licenses/by/4.0/)

[Findings](#findings) · [Reproduce](#reproduce-the-results) · [Use the data](#use-the-data) · [Collect rollouts](#collect-new-rollouts) · [Extend](#extend-it) · [Tables](results/tables.md)

<img src="assets/stall.gif" width="100%" alt="The same stalled robot continued in three ways. Continue and Re-query hover beside the sink until the step limit. Home drives back to the start pose, then reaches the tap and turns it on.">

<sub>One stall, continued in three ways from the same saved state. The robot has to turn on the tap (circle). Here Home succeeds, but
three other Home rollouts from this stall did not: one example proves nothing, so we ran more than 17,000 rollouts.</sub>

</div>

## The question

Robots controlled by vision-language-action (VLA) policies often stall partway through a long task. A common fix detects the
stall, moves the arm back to an earlier pose and lets the policy try again. But the policy is then also queried afresh. **Is
it the move that helps, or just the new query?**

<p align="center"><img src="assets/readme/protocol.png" width="88%" alt="The policy works in a loop of query and action chunk. After a stall alarm, Continue finishes the chunk, Re-query drops it and queries at once, and Home drops it, drives home and then queries."></p>

We save the simulator state at each stall and compare three ways to go on:

| | After the alarm, the robot | Compared with the row above, this shows |
|---|---|---|
| **Continue** | goes on as if nothing had happened | |
| **Re-query** | drops the planned actions and queries the policy in place | the effect of interrupting |
| **Home** | drives to its start pose, then queries the policy | the effect of the move |

## Findings

1,138 stalls in eleven runs, four policies (GR00T N1.5, pi0.5, REKI-2B, Xiaomi-Robotics-1), eight household tasks in RoboCasa365.

| Home − Re-query | Success, percentage points | 95% CI |
|---|---:|:---:|
| All stalls | **+1.3** | −0.6 to 3.1 |
| GR00T on PreSoakPan | **+16.4** | 10.3 to 22.5 |
| All stalls without PreSoakPan | **−1.0** | −2.9 to 0.9 |
| XR-1 on the four held-out tasks | **−7.2** | −15.1 to −0.3 |

**1. There is no clear gain on average.** GR00T gains on PreSoakPan. Elsewhere we found no clear gain, and on tasks held out
from the design of the procedure XR-1 did worse, a result that does not survive a Holm correction over the eleven planned tests.
The gain of GR00T trained on 10% of the data does (adjusted p = 0.004 in its repeat). Before that last run the average over ten runs was +1.9 (0.1 to 3.8).

<p align="center"><img src="assets/readme/runs.png" width="80%" alt="Home minus Re-query in each of the eleven runs, with PreSoakPan shown separately from the other tasks."></p>

**2. Going home rescues lost episodes and breaks good ones.** It helps when continuing would fail anyway (+5.3 points), and
hurts when the alarm was false, that is, when the original episode went on to succeed (−21.6 points).
When the return came within 10 cm of the start pose, false alarms still cost 15.5 points.
With fewer than 400 steps left at the alarm, Home hardly helped lost episodes (+0.1) and false alarms cost 54.4 points.

<p align="center"><img src="assets/readme/who_gains.png" width="80%" alt="Effect of Home for lost, uncertain and false-alarm stalls, and the contribution of each group to the average of 1.3 points."></p>

**3. It seems to pay off when little is left to do.** In three tasks Home makes GR00T more likely to turn the tap on (a). But only where
the tap is the last step does most of this carry over to the whole task (b).

<p align="center"><img src="assets/readme/tap.png" width="80%" alt="How often GR00T turned the tap on, and how often it finished the task, after Re-query and after Home, in three tasks."></p>

These splits by task and by type of stall were made after seeing the data. All numbers are in [results/tables.md](results/tables.md).

<details>
<summary><b>Three stalls from start to finish: rescued, blocked and broken by the return</b></summary>
<br>
<p align="center"><img src="assets/readme/examples.png" width="85%" alt="Frames and timelines of three stalls, in PreSoakPan, LoadDishwasher and ScrubCuttingBoard."></p>
</details>

## Reproduce the results

No GPU and no simulator needed.

```bash
git clone https://github.com/hiwe0305/vla-stall-recovery && cd vla-stall-recovery
pip install -e ".[figures,dev]"
scripts/download_data.sh             # 470 MB unpacked, into data/runs
python -m stallrec.analysis.results  # every number of the paper -> results/results.json
python -m stallrec.analysis.tables   # Tables 1 to 4, S1 to S3   -> results/tables.md
python -m stallrec.figures           # Figures 1 to 5            -> results/figures/
pytest                               # about 3 min
```

The tests check that the stored rollouts are the planned ones and that the analysis gives exactly the stored results.

## Use the data

The records are on Hugging Face: [**hiwe0305/vla-stall-recovery**](https://huggingface.co/datasets/hiwe0305/vla-stall-recovery).

```python
from datasets import load_dataset

rollouts = load_dataset("hiwe0305/vla-stall-recovery", "rollouts", split="train").to_pandas()
```

| Table | One row is | Rows |
|---|---|---:|
| `rollouts` | a rollout from the moment of a stall alarm | 15,039 |
| `perfect_timing` | a rollout of the study with perfect timing | 2,418 |
| `episodes` | an original episode: outcome, stages, scene | 3,060 |
| `trajectories` | its actions and simulator states | 3,060 |

[data/README.md](data/README.md) explains the columns, and which rollouts are left out and why.

## Collect new rollouts

This needs a GPU with 24 GB, the simulator and the published checkpoints: [docs/SIMULATION.md](docs/SIMULATION.md).

```bash
scripts/setup_simulator.sh
scripts/download_checkpoints.sh gr00t_10p
scripts/collect.sh gr00t_10p
```

## Extend it

* **Another policy**: add an adapter with a `chunk(obs, seed)` method to `src/stallrec/policies/`, its properties to
  `policies/spec.py`, and a run to `configs/runs.toml`.
* **Another recovery**: add its target or motion to `Watch.target` and `run_recovery` in `src/stallrec/sim/rollouts.py`, and
  compare it with `requery`, not only with `continue`.

```
configs/            runs, shared settings, seeds, and the dated plans with their decision rules
src/stallrec/
├── alarms.py       the two stall alarms
├── plans.py        which rollouts a run consists of
├── sim/            exact replay to a stall, return motions, rollouts
├── policies/       policy server, and one adapter per policy
├── analysis/       statistics and tables
├── figures/        figures and the moving image
└── export.py       the published data set
scripts/            installation, collection, data
tests/              tests; the logic of the rollouts runs on a small fake simulator
results/            stored results, tables and figures
docs/               how to run the simulator
```

The [dated plans](configs/plans/README.md) were written before each run and keep a log of changes and results.

<details>
<summary><b>What was checked, and what was not</b></summary>

* The code was reorganized after the data were collected. On the fake simulator, it gives the same records as the original
  collection code in every configuration of policy, alarm and step limit that we compared (`tests/golden.json` keeps the
  outcomes).
* In the real simulator, one stored episode was replayed and the robot driven home; the return matched the record. It has
  **not** been used for a full collection there. `python -m stallrec.sim.check_restore` runs this test on your installation.
* The simulator repeats a stored episode bit by bit only on similar hardware and with the same library versions. With the
  original seed, between 45% and 77% of the GR00T rollouts repeated the original actions (`repeatability` in
  `results/results.json`).
* Part of the first run (`gr00t_full`) was collected with an earlier version of the replay; see
  [data/README.md](data/README.md#two-versions-of-the-replay).

</details>

## Citation and licences

Please cite the paper if you use the code or the records: [CITATION.cff](CITATION.cff).

The code is under the [MIT licence](LICENSE), the records under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
images show RoboCasa365 scenes; the icon fonts have their own [licences](assets/fonts/README.md). The simulator, the policies
and their weights are not included and have their own licences.
