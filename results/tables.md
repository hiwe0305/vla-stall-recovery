# Tables

Written by `python -m stallrec.analysis.tables` from results.json.

## Table 1. Going back with perfect timing (62 failed GR00T episodes)

| Where the robot restarts | How | Success (%) | Gain over staying (pp, 95% CI) |
|---|---|---|---|
| Stay in place | - | 11.7 | - |
| Lift the hand | driven | 8.1 | -3.6 [-8.1, 1.6] |
| 150 steps earlier | placed | 12.1 | +0.4 [-5.2, 5.6] |
| Last gripper change | placed | 14.5 | +2.8 [-4.8, 10.9] |
| Home pose | placed | 24.6 | +12.9 [4.8, 21.4] |
| Pose at the start of the stage | placed | 27.4 | +15.7 [7.3, 24.6] |
| Whole scene at the start of the stage | restored | 38.3 | +26.6 [16.1, 37.9] |
| Home pose | driven | 19.4 | +7.7 [1.2, 14.5] |
| Pose at the start of the stage | driven | 19.4 | +7.7 [2.0, 14.1] |

## Table 2. All eleven runs

| Run | Episodes | Base success (%) | Stalls (false) | Continue (%) | Re-query (%) | Home (%) | Home - Re-query (pp, 95% CI) |
|---|---|---|---|---|---|---|---|
| GR00T, full (first run) | 200 | 61 | 71 (8) | 19.4 | 23.2 | 29.6 | +6.3 [-2.8, 15.5] |
| GR00T, full, fresh episodes | 460 | 70 | 100 (20) | 16.5 | 17.0 | 19.8 | +2.8 [-3.5, 9.2] |
| GR00T, 30% data | 200 | 44 | 86 (7) | 10.2 | 12.2 | 11.3 | -0.9 [-6.1, 4.4] |
| GR00T, 10% data | 200 | 36 | 92 (6) | 6.0 | 6.5 | 13.3 | +6.8 [1.6, 12.2] |
| GR00T, 10%, fresh episodes | 240 | 37 | 130 (10) | 11.3 | 11.2 | 21.9 | +10.8 [4.8, 16.7] |
| pi0.5 | 200 | 27 | 102 (7) | 4.7 | 4.9 | 3.4 | -1.5 [-4.4, 1.5] |
| REKI-2B | 300 | 41 | 100 (8) | 10.8 | 11.5 | 9.2 | -2.2 [-8.0, 3.5] |
| XR-1 | 400 | 72 | 83 (18) | 25.1 | 22.3 | 24.1 | +1.8 [-4.8, 8.7] |
| GR00T, full, gripper alarm | 400 | 58 | 136 (16) | 13.1 | 11.8 | 8.8 | -2.9 [-8.1, 1.8] |
| GR00T, full, scene alarm | 400 | 58 | 155 (16) | 9.0 | 12.3 | 12.2 | -0.1 [-4.5, 4.2] |
| XR-1, held-out tasks | 400 | 60 | 83 (16) | 20.5 | 20.8 | 13.6 | -7.2 [-15.1, -0.3] |

## Table 3. Success by whether the first return came within 10 cm of the start pose

| Stalls | First return | n | Continue (%) | Re-query (%) | Home (%) | Home - Re-query (pp, 95% CI) |
|---|---|---|---|---|---|---|
| False alarms, all runs | reached home | 100 | 68.3 | 69.8 | 54.2 | -15.5 [-23.8, -7.1] |
| False alarms, all runs | stopped short | 32 | 64.8 | 64.8 | 24.2 | -40.6 [-55.6, -25.0] |
| False alarms, XR-1 on held-out tasks | reached home | 7 | 71.4 | 82.1 | 57.1 | -25.0 [-60.7, 10.7] |
| False alarms, XR-1 on held-out tasks | stopped short | 9 | 88.9 | 91.7 | 11.1 | -80.6 [-100.0, -55.6] |
| Lost cases, all runs | reached home | 534 | 0.0 | 1.9 | 9.1 | +7.3 [5.3, 9.3] |
| Lost cases, all runs | stopped short | 342 | 0.0 | 1.2 | 3.4 | +2.2 [0.4, 4.1] |

## Table 4. Home - Re-query, split into the time lost and the rest of the return

| Stalls | n | Re-query (%) | Re-query, shortened (%) | Home (%) | Lost time (pp, 95% CI) | Rest of the return (pp, 95% CI) |
|---|---|---|---|---|---|---|
| All stalls | 1138 | 13.3 | 11.4 | 14.6 | -1.9 [-2.6, -1.3] | +3.2 [1.4, 4.9] |
| All stalls without PreSoakPan | 927 | 13.6 | 11.5 | 12.6 | -2.1 [-2.9, -1.4] | +1.1 [-0.7, 2.9] |
| Lost cases | 876 | 1.6 | 1.2 | 6.9 | -0.4 [-0.7, -0.1] | +5.7 [4.3, 7.1] |
| Uncertain cases | 130 | 36.2 | 30.4 | 33.5 | -5.8 [-9.0, -3.0] | +3.1 [-4.8, 11.4] |
| False alarms | 132 | 68.6 | 60.4 | 47.0 | -8.1 [-12.2, -4.5] | -13.4 [-21.0, -5.9] |
| False alarms, GR00T and pi0.5 | 90 | 64.4 | 60.6 | 49.4 | -3.9 [-6.8, -1.2] | -11.1 [-20.0, -2.2] |

## Table S1. Success by the number of steps left at the alarm

| Stalls | Steps left | n | Continue (%) | Re-query (%) | Home (%) | Home - Re-query (pp, 95% CI) |
|---|---|---|---|---|---|---|
| All stalls | under 400 | 230 | 6.4 | 6.3 | 2.3 | -4.0 [-6.7, -1.7] |
| All stalls | 400 to 799 | 365 | 9.9 | 10.8 | 9.8 | -0.9 [-3.9, 2.1] |
| All stalls | 800 or more | 543 | 17.2 | 18.0 | 23.0 | +5.0 [2.0, 7.9] |
| Lost cases | under 400 | 210 | 0.0 | 0.2 | 0.4 | +0.1 [-0.6, 0.8] |
| Lost cases | 400 to 799 | 301 | 0.0 | 1.2 | 4.6 | +3.3 [1.6, 5.2] |
| Lost cases | 800 or more | 365 | 0.0 | 2.7 | 12.6 | +9.9 [6.9, 12.9] |
| False alarms | under 400 | 17 | 82.4 | 79.4 | 25.0 | -54.4 [-75.0, -32.4] |
| False alarms | 400 to 799 | 32 | 67.2 | 73.4 | 41.4 | -32.0 [-46.5, -16.9] |
| False alarms | 800 or more | 83 | 64.6 | 64.5 | 53.6 | -10.8 [-19.4, -2.4] |
| All stalls without PreSoakPan | under 400 | 211 | 6.6 | 6.9 | 2.5 | -4.4 [-7.2, -1.9] |
| All stalls without PreSoakPan | 400 to 799 | 321 | 9.7 | 10.7 | 9.4 | -1.3 [-4.4, 1.8] |
| All stalls without PreSoakPan | 800 or more | 395 | 18.7 | 19.6 | 20.6 | +1.0 [-2.3, 4.4] |

## Table S2. The comparison planned for each run, in the order of the runs (first run: all 200 episodes)

| Run | Planned comparison | Difference (pp, 90% CI) | Reading | Holm-adjusted p |
|---|---|---|---|---|
| GR00T, full (first run) | Best return (Home) - Re-query | +2.2 [-0.5, 5.0] | no benefit shown | 1.000 |
| GR00T, full, gripper alarm | Home - Continue | -4.2 [-8.6, 0.0] | inconclusive | 0.852 |
| GR00T, full, fresh episodes | Home - Continue | +3.2 [-1.8, 8.2] | inconclusive | 1.000 |
| pi0.5 | Home - Re-query | -1.5 [-3.9, 1.0] | equivalent | 1.000 |
| REKI-2B | Home - Re-query | -2.2 [-7.0, 2.5] | inconclusive | 1.000 |
| XR-1 | Home - Re-query | +1.8 [-3.9, 7.5] | inconclusive | 1.000 |
| GR00T, full, scene alarm | Home - Re-query | -0.1 [-3.8, 3.5] | equivalent | 1.000 |
| GR00T, 30% data | Home - Re-query | -0.9 [-5.2, 3.5] | inconclusive | 1.000 |
| GR00T, 10% data | Home - Re-query | +6.8 [2.4, 11.4] | benefit | 0.119 |
| GR00T, 10%, fresh episodes | Home - Re-query | +10.8 [5.8, 15.8] | benefit | 0.004 |
| XR-1, held-out tasks | Home - Re-query | -7.2 [-13.6, -1.2] | harm | 0.511 |

## Table S3. Home - Re-query by task (pp, stalls in parentheses), discovery tasks

| Run | PreSoakPan | RinseSinkBasin | StackBowlsCabinet | WashLettuce |
|---|---|---|---|---|
| GR00T, full (first run) | +15.8 (19) | +4.3 (23) | -3.6 (14) | +6.7 (15) |
| GR00T, full, fresh episodes | +14.5 (19) | -5.6 (36) | +5.3 (19) | +3.8 (26) |
| GR00T, 30% data | +1.1 (22) | +3.1 (32) | -9.4 (16) | -3.1 (16) |
| GR00T, 10% data | +11.7 (32) | 0.0 (22) | +4.4 (17) | +8.3 (21) |
| GR00T, 10%, fresh episodes | +27.7 (47) | +2.0 (38) | +2.4 (21) | -1.0 (24) |
| pi0.5 | -2.6 (29) | -1.7 (43) | 0.0 (19) | 0.0 (11) |
| REKI-2B | -1.5 (17) | +4.6 (27) | -7.0 (25) | -4.8 (31) |
| XR-1 | +7.7 (26) | -14.3 (14) | +9.1 (22) | -2.4 (21) |

## Table S3. Home - Re-query by task (pp, stalls in parentheses), held-out tasks

| Run | KettleBoiling | LoadDishwasher | ScrubCuttingBoard | StoreLeftoversInBowl |
|---|---|---|---|---|
| GR00T, full, gripper alarm | +4.5 (28) | -1.3 (39) | -28.1 (16) | -0.5 (53) |
| GR00T, full, scene alarm | +1.9 (26) | -4.5 (33) | +3.2 (39) | -0.7 (57) |
| XR-1, held-out tasks | -8.3 (15) | -5.5 (32) | -18.8 (8) | -5.4 (28) |

## Fig. 5. Successful rollouts from the three stalls

| Stall | Original | Continue | Re-query | Home |
|---|---|---|---|---|
| PreSoakPan | failed | 0 of 4 | 0 of 2 | 1 of 4 |
| LoadDishwasher | failed | 2 of 4 | 0 of 2 | 0 of 4 |
| ScrubCuttingBoard | succeeded | 3 of 4 | 2 of 2 | 0 of 4 |
