# Recovery of stalled vision-language-action policies in RoboCasa365

![One stall, continued in three ways from the same saved state: Continue, Re-query and Home](../assets/stall.gif)

17,457 rollouts from stalled states, and the 3,060 original episodes they start from, with every action and the simulator
state every 10 steps. These are the records behind all tables and figures of *When Does Sending a Stalled Robot Home Help? A
Paired Audit of Training-Free Recovery for Vision-Language-Action Policies*.

A robot that follows a vision-language-action (VLA) policy often stalls partway through a long task. From the same stalled
state, the simulated robot either **continues**, **re-queries** the policy in place, or first goes **home** and then queries
the policy. The records cover four policies (GR00T N1.5 with three amounts of data, pi0.5, REKI-2B and
Xiaomi-Robotics-1) on eight household tasks of RoboCasa365.

Code: [github.com/hiwe0305/vla-stall-recovery](https://github.com/hiwe0305/vla-stall-recovery). Licence: CC BY 4.0.

![After a stall alarm, Continue finishes the planned actions, Re-query drops them and queries the policy at once, and Home drives to the start pose first](../assets/readme/protocol.png)

![Home minus Re-query in each of the eleven runs](../assets/readme/runs.png)

*Effect of the return on task success in each run (number of stalls in parentheses). GR00T gains on PreSoakPan; elsewhere we
found no clear gain, and XR-1 lost success on the held-out tasks.*

## Use

```python
from datasets import load_dataset

rollouts = load_dataset("hiwe0305/vla-stall-recovery", "rollouts", split="train").to_pandas()
main = rollouts[rollouts.valid & (rollouts.study == "rollouts")]
main.groupby(["run", "arm"]).success.mean()
```

These raw means are not the results of the paper. They mix stalls that have different numbers of rollouts, and some arms were
run on a part of the stalls only. The paper first averages within each stall and compares the arms on the same stalls; the code
repository does this.

| Table | One row is | Rows |
|---|---|---|
| `rollouts` | a rollout from the moment of a stall alarm | 15,039 |
| `perfect_timing` | a rollout of the study with perfect timing (Table 1 of the paper) | 2,418 |
| `episodes` | an original episode: outcome, stages, scene | 3,060 |
| `trajectories` | the actions and simulator states of an original episode | 3,060 |
| `raw/` | the same records as the code reads them, one archive per run | |

All tables share `run`, `task` and `episode`. There are no camera images or videos. To reproduce the paper, use the script
`scripts/download_data.sh` of the code repository, which unpacks `raw/`.

## Runs

| Run | Policy and checkpoint | Tasks | Episodes | Alarm |
|---|---|---|---|---|
| `gr00t_full` | GR00T N1.5, all target-task demonstrations | discovery | 200 | gripper |
| `gr00t_full_fresh` | same | discovery | 460 | gripper |
| `gr00t_full_fresh_stage_start` | same, arm `stage_start` on 63 stalls | discovery | those of `gr00t_full_fresh` | gripper |
| `gr00t_full_heldout` | same | held out | 400, and 60 for screening | gripper |
| `gr00t_full_heldout_scene` | same | held out | those of `gr00t_full_heldout` | scene |
| `gr00t_30p`, `gr00t_10p` | GR00T N1.5, 30% and 10% of the demonstrations | discovery | 200 each | gripper |
| `gr00t_10p_fresh` | 10% | discovery | 240 | gripper |
| `gr00t_30p_extra`, `gr00t_10p_extra` | 600 more steps, on part of the stalls | discovery | those of `gr00t_30p`, `gr00t_10p` | gripper |
| `pi05` | pi0.5 | discovery | 200 | gripper |
| `reki` | REKI-2B | discovery | 300 | gripper |
| `xr1` | Xiaomi-Robotics-1 | discovery | 400 | gripper |
| `xr1_heldout` | same, with four `requery` rollouts per stall instead of two | held out | 400, in the scenes of `gr00t_full_heldout` | gripper |

Discovery tasks: PreSoakPan, RinseSinkBasin, StackBowlsCabinet, WashLettuce. Held-out tasks: KettleBoiling, LoadDishwasher,
ScrubCuttingBoard, StoreLeftoversInBowl. The runs that reuse the episodes of another run have no rows in `episodes` and
`trajectories`.

## Columns

Steps are simulator control steps, counted from the start of the episode. An empty value (null) means that the field does not
apply or was not recorded.

**All tables**: `run`, `policy` (`gr00t`, `pi05`, `reki`, `xr1`), `task`, `task_set` (`discovery`, `held_out`, `screening`),
`episode`.

**`rollouts` and `perfect_timing`**

| Column | Meaning |
|---|---|
| `arm`, `j`, `policy_seed` | what the robot does at the stall; number of the rollout; its seed. Rollouts with the same `j` share the seed |
| `env_seed` | seed of the scene. Intervals in the paper resample scenes |
| `start` | step at which the rollout leaves the original episode |
| `horizon` | step limit of the original episode |
| `original_success` | whether the original episode succeeded |
| `success`, `success_step`, `end_step` | outcome. `success` is null if the rollout is not valid |
| `completed_stages` | stages completed at the end |
| `valid`, `exclusion_reason` | whether the analyses may use the rollout; if not, why (see below) |
| `replay_ok`, `replay_max_diff` | whether the replay to `start` reached the stored states exactly; the largest difference |

**`rollouts` only**

| Column | Meaning |
|---|---|
| `study` | `rollouts`, or `first_replay` (see below) |
| `alarm_type`, `alarm`, `threshold` | which alarm; its step; the number of quiet steps that sets it off. If the original episode succeeded, the alarm was false |
| `extra_steps` | steps allowed after `horizon` |
| `n_recoveries`, `recoveries` | the interventions: start `t` and end `t_end`, duration `steps` of the return, and the distances from the target at its end (`pos_err_m` for the hand, `base_err_m` for the base) |
| `stage_events` | stages of the rollout, only in the runs with extra steps |
| `first_call` | index, in the seed sequence, of the first policy query after `start`: 0, or for `same_seed` that of the original episode |
| `reproduced`, `stopped_early` | arm `same_seed` only: whether the actions repeated those of the original episode. It stops once at least 320 steps have agreed; its outcome is then **copied from the original episode** |
| `n_compared`, `first_chunk_max_diff`, `first_step_over_tol` | arms `continue` and `same_seed`: number of steps compared with the original actions; largest difference in the first action chunk; first step that differs |
| `error` | message of the two rollouts that stopped on a software error |

**`perfect_timing` only**: `stage` (the stalled stage), `stage_start`, `steps_left`, `target_step` (step of the original episode
whose pose is the target), `penetration` (overlap of a placed pose with the scene, in metres), `return` (as in `recoveries`).

**`episodes`**: `env_seed`, `policy_seed`, `horizon`, `success`, `success_step`, `steps`, `num_stages` and `events` (when each
stage was entered and completed; empty for the held-out tasks, which have no stage definition), `layout_id`, `style_id`
(kitchen), `instruction`, `scene_json` (the scene as RoboCasa describes it; `{THIRD_PARTY}` stands for the directory in which
RoboCasa is installed), `state_hash` (fingerprint of the first state).

**`trajectories`**: five `action.*` columns with one entry per step; `state_step`, `qpos` and `qvel` with the steps and MuJoCo
states. The size of a state depends on the objects in the scene.

## What is excluded or missing

| `exclusion_reason` | Rollouts | Why |
|---|---|---|
| `camera_failure` | 84 | In at least one frame all three images were black or flat, so the policy was blind. |
| `pose_overlap` | 42 | Perfect timing only: the pose in which the robot was placed overlapped the scene by more than 1 cm. The rule was fixed before the study. The rollouts were not run. |
| `software_error` | 2 | The policy server failed. |

* `pose_overlap` concerns 42 of the 1,050 rollouts with a placed pose (4.0%), in 13 episodes. Table 1 of the paper compares only
  episodes that have every arm, which leaves 62 of 75. With all 75, and the excluded rollouts counted as failures, the gain
  over staying in place is 11.0 percentage points (95% CI 3.7 to 18.7) for the home pose and 12.0 (4.7 to 19.7) for the pose
  at the start of the stage. The paper reports 12.9 (4.8 to 21.4) and 15.7 (7.3 to 24.6).
* The paper counts 99 camera failures. The other 15 belong to a preliminary pi0.5 run that it does not use.
* 10 planned rollouts of `gr00t_full_heldout` (StoreLeftoversInBowl) were lost with a cloud machine.

## Two versions of the replay

To start a rollout at a stall, the actions of the original episode are replayed. The first version of this replay rendered
one more observation at the stall, which made the later robot states in the observations 2 ms older than in the original
episode. The current version avoids this. In `gr00t_full`, the arms other than `continue` and `same_seed`, and the study
with perfect timing, were collected with the first version. All other runs used the current one. `first_replay` holds the
`continue` and `same_seed` rollouts of the first version, with which the paper compares the two versions, and a first
attempt to correct it (`same_seed_clocks_kept`). The code repository contains only the current version.

## Versions

* **v1.1** adds `xr1_heldout`. All other records are those of v1.0.
* **v1.0**: the first ten runs, their side studies and the study with perfect timing.

## Files in `raw/`

`raw/<run>.tar.gz` unpacks to:

```
runs/<run>/
  episodes/<Task>/<episode>.json        original episode
  episodes/<Task>/<episode>.npz         act_keys names the parts of the action, act0, act1, ... hold them;
                                        ckpt_t, qpos, qvel hold the steps and the states
  episodes/<Task>/<episode>.meta.json   its scene
  rollouts/<Task>/<episode>_<arm>_<j>.json
  timed/                                the study with perfect timing (only gr00t_full)
  first_replay/                         only gr00t_full
  excluded/<study>/                     camera failures. In these files `excluded` is false: the directory marks them.
                                        `excluded: true` in timed/ marks a pose overlap
```
