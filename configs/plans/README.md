# Dated plans

Before each run we wrote down its question, its settings and the rule for reading the result. These are those files, with
the log of every change and result. They are records, not documentation: they keep the names we used at the time, and
the paper later revised some of their readings.

For publication we changed the file names, and removed private notes (accounts, internal file paths, quotes from
messages). Rules, thresholds, dates and numbers are unchanged.

| File | Runs |
|---|---|
| `01_perfect_timing`, `02_return_targets` | `gr00t_full`, study `timed` (Table 1) |
| `03_online_first_run`, `05_continue_arm_and_replay` | `gr00t_full` |
| `04_pi05_screen` | choice of pi0.5 and its original episodes |
| `06_heldout_tasks` | `gr00t_full_heldout` |
| `07_fresh_episodes` | `gr00t_full_fresh` |
| `08_pi05`, `09_reki`, `10_xr1` | `pi05`, `reki`, `xr1` |
| `11_scene_alarm` | `gr00t_full_heldout_scene` |
| `12_reki_memory_reset` | `reki`, arm `home_reset_memory` |
| `13_less_data`, `14_less_data_fresh` | `gr00t_30p`, `gr00t_10p`; `gr00t_10p_fresh` |
| `15_extra_time` | `gr00t_30p_extra`, `gr00t_10p_extra` |
| `16_stage_start_online` | `gr00t_full_fresh_stage_start` |
| `17_xr1_heldout` | `xr1_heldout` |

## Old and new names

| In the plans | Now |
|---|---|
| base run, base episode | original episode |
| placebo, AUfreshL (AUfresh: first version of the replay) | `continue` |
| AUsameL (AUsame, AUsameP) | `same_seed` |
| reseed, R3reseed | `requery` |
| home, R3home; home_j; home_mr | `home`; `home_jointpath`; `home_reset_memory` |
| lift, lookback, grip, stage | `lift`, `lookback`, `last_grip_change`, `stage_start` |
| A; B, Bc; C | `scene_at_stage_start`; `stage_start_placed`, `stage_start_driven`; `stay` |
| H, Hc, Hj; L; G; Z | `home_placed`, `home_driven`, `home_jointpath`; `lookback_placed`; `grip_change_placed`; `lift` |
| D | `threshold` |
| trigger; branch item | alarm; rollout |
| tau_return; tau_reroll; tau_total | Home − Re-query; Re-query − Continue; Home − Continue |
| C4, R2, R3, audit; step 2 (S2); step 3 (S3) part R | `gr00t_full`; `gr00t_full_heldout`; `gr00t_full_fresh` |
| P5-S, RK, XR, TRIG, CP (G30, G10), CPR, HX, BC-REP, XH | the runs of files 08 to 17 |
| CU | compute units of the cloud service |

File names such as `c4_rollouts.py`, `s2_seeds.json` or `data/c4_rep` belong to the original code.
