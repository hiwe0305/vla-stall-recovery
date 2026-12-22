# Collecting rollouts

Needed: Linux, an NVIDIA GPU with 24 GB (we used an L4; the original pi0.5 episodes partly on an A100), about 60 GB of
disk, [uv](https://docs.astral.sh/uv/), and for videos `ffmpeg`.

## 1. Install

The simulator and each policy have conflicting requirements, so each gets its own environment in `.venvs/`.

```bash
scripts/setup_simulator.sh      # RoboCasa365, robosuite, MuJoCo and GR00T: .venvs/sim, with 10 GB of kitchen assets
scripts/setup_pi05.sh           # only for the run pi05
scripts/setup_reki.sh           # only for reki
scripts/setup_xr1.sh            # only for xr1
scripts/download_checkpoints.sh gr00t gr00t_30p gr00t_10p pi05 reki xr1      # those you need
```

## 2. Check the installation

This replays one stored episode to its alarm, drives the robot home and compares the return with the stored one. It needs
the records (`scripts/download_data.sh`) but no checkpoint.

```bash
MUJOCO_GL=egl .venvs/sim/bin/python -m stallrec.sim.check_restore
```

The reset should be identical, or equal up to rounding on another CPU. If it differs, a version is not the one of
`scripts/setup_simulator.sh`, or the assets are incomplete.

## 3. Collect

```bash
scripts/collect.sh gr00t_10p                    # original episodes, then the arms from every alarm
scripts/collect.sh gr00t_full originals timed   # the study with perfect timing
N=5 VIDEO=1 scripts/collect.sh pi05             # five workers, with videos
```

Each rollout is one file, and existing files are skipped. With the published records in `data/runs` there is nothing left
to do, so for a new collection use another directory:

```bash
STALLREC_DATA=$PWD/data/new scripts/collect.sh gr00t_10p
```

The alarm threshold of an episode depends on the other episodes of the run, so the arms start only when all original episodes
exist. Runs with `episodes_of` or `scenes_of` in `configs/runs.toml` also need the episodes of that run in the same data
directory.

If you replay **published** episodes on your own machine, add `ARGS=--allow-rounding`: the stored state is then put back
every 10 steps instead of being compared bit by bit.

On one L4, the 200 episodes of `gr00t_10p` with their arms took about 10 hours, and the 300 of `reki` about 20.

## 4. Look for failed cameras

Rarely, rendering fails and the policy sees black images. With the videos of `VIDEO=1`:

```bash
.venvs/sim/bin/python -m stallrec.sim.render_check --run gr00t_10p           # list the rollouts
.venvs/sim/bin/python -m stallrec.sim.render_check --run gr00t_10p --apply   # move them to excluded/
```

## How a rollout starts at a stall

Setting the simulator to a stored state is not enough: the counters of the task, the goals of the arm controller and the
ramp of the gripper command are not part of it. `sim/replay.py` therefore resets the scene of the episode and replays its
actions. The cameras are off on the way and on for the last step, with the sampling clocks of an uninterrupted episode.
REKI-2B has a memory, which is rebuilt by repeating its earlier queries on the replayed images. XR-1 sees four frames, which
are rendered at the end of the replay.

## The stills of Figures 1 and 5

```bash
.venvs/sim/bin/python -m stallrec.sim.film --run gr00t_10p_fresh --task PreSoakPan --episode 51 \
  --rollouts original home_0 requery_0 continue_0        # with the policy server running
.venvs/sim/bin/python -m stallrec.figures.stills PreSoakPan_051
```
