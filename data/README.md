# The records

All records behind the tables and figures of *When Does Sending a Stalled Robot Home Help?*, as one archive per run, with
`rollouts.csv` (one line per rollout, for a quick look) and `SHA256SUMS`. `scripts/download_data.sh` of the code
repository unpacks them into `data/runs`. Licence: CC BY 4.0.

```
runs/<run>/
  episodes/<Task>/<episode>.json        original episode: outcome, seeds, completed stages
  episodes/<Task>/<episode>.npz         its actions, and the simulator state every 10 steps
  episodes/<Task>/<episode>.meta.json   its scene, as RoboCasa describes it
  rollouts/<Task>/<episode>_<arm>_<j>.json    rollout j of an arm, from the alarm of that episode
  timed/                                the study with perfect timing (Table 1; only gr00t_full)
  first_replay/                         see below (only gr00t_full)
  excluded/<study>/                     rollouts left out because their cameras failed
```

| Run | Policy and checkpoint | Tasks | Episodes | Alarm |
|---|---|---|---|---|
| `gr00t_full` | GR00T N1.5, all target-task demonstrations | discovery | 200 | gripper |
| `gr00t_full_fresh` | same | discovery | 460 | gripper |
| `gr00t_full_fresh_stage_start` | same, arm `stage_start` on 63 stalls | discovery | those of `gr00t_full_fresh` | gripper |
| `gr00t_full_heldout` | same | held out | 400, and 60 for screening | gripper |
| `gr00t_full_heldout_scene` | same | held out | those of `gr00t_full_heldout` | scene |
| `gr00t_30p`, `gr00t_10p` | GR00T N1.5, 30% and 10% of the demonstrations | discovery | 200 each | gripper |
| `gr00t_10p_fresh` | 10% | discovery | 240 | gripper |
| `gr00t_30p_extra`, `gr00t_10p_extra` | 600 more steps, on part of the stalls | discovery | those of the runs above | gripper |
| `pi05` | pi0.5 | discovery | 200 | gripper |
| `reki` | REKI-2B | discovery | 300 | gripper |
| `xr1` | Xiaomi-Robotics-1 | discovery | 400 | gripper |

Discovery tasks: PreSoakPan, RinseSinkBasin, StackBowlsCabinet, WashLettuce. Held-out tasks: KettleBoiling, LoadDishwasher,
ScrubCuttingBoard, StoreLeftoversInBowl.

## Fields

**Original episode**: `env_seed`, `policy_seed`, `horizon` (step limit), `success`, `success_step`, `steps`, `num_stages`
and `events` (one entry per stage: `entered_step`, `completed_step`; empty for the held-out tasks, which have no stage
definition), `state_hash` (fingerprint of the first state).

**Arrays of an episode**: `act_keys` names the parts of the action and `act0`, `act1`, ... hold them, one row per step;
`ckpt_t`, `qpos`, `qvel` hold the steps and the MuJoCo states. `stallrec.records.load_trace` reads them.

**Rollout**:

| Field | Meaning |
|---|---|
| `arm`, `j`, `policy_seed` | arm (all arms: `src/stallrec/plans.py`), number of the rollout, its seed. Rollouts with the same `j` share the seed |
| `alarm`, `threshold` | step of the alarm; the number of quiet steps that sets it off |
| `start` | step at which the rollout leaves the original episode: the alarm, or the next scheduled query |
| `original_success` | whether the original episode succeeded, so that the alarm was false |
| `success`, `success_step`, `end_step` | outcome |
| `completed_stages` | stages completed at the end |
| `recoveries` | each intervention: its step `t`, the duration `steps` of the return, the distances from the target at its end (`pos_err_m` for the hand, `base_err_m` for the base) |
| `replay_ok`, `replay_max_diff` | whether the replay reached the stored states exactly; the largest difference |
| `reproduced`, `n_compared` | arm `same_seed`: whether the actions repeated those of the original episode |
| `stage`, `stage_start`, `steps_left`, `penetration` | study with perfect timing: the stalled stage, its start, the steps left, the overlap of a placed pose with the scene |

In the scene files, `{THIRD_PARTY}` stands for the directory in which RoboCasa is installed.

## What is missing or left out

* **Failed cameras**: 97 rollouts had a frame in which all three images were black or flat. They are left out of every
  analysis. 82 of them are in `excluded/`; the other 15 belong to a preliminary pi0.5 run that the paper does not use.
* **Lost rollouts**: 10 planned rollouts of `gr00t_full_heldout` (StoreLeftoversInBowl) were lost with a cloud machine.
* **Reused episodes**: the runs without an `episodes` directory reuse those of another run (`episodes_of` in
  `configs/runs.toml`).

## Two versions of the replay

To start a rollout at a stall, the actions of the original episode are replayed. The first version of this replay rendered
one more observation at the stall, which made the later robot states in the observations 2 ms older than in the original
episode. The current version avoids this. In `gr00t_full`, the arms other than `continue` and `same_seed`, and the study
with perfect timing, were collected with the first version. All other runs used the current one. `first_replay` holds the
`continue` and `same_seed` rollouts of the first version, with which the paper compares the two versions, and a first
attempt to correct it (`same_seed_clocks_kept`). The code of this
repository contains only the current version.
