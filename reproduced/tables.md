# Result tables of the revised paper

## Table 6: LoS on 20 test days under fixed staffing (five seeds, *: ten seeds)

| Method | Dynamic | Static | Unlimited |
|---|---|---|---|
| Greedy | 306.7 | 315.9 | 305.1 |
| Lab-first greedy | 308.1 | 316.9 | 305.5 |
| Bottleneck-first | 317.9 | 322.4 | 294.6 |
| Results-first | 317.4 | 327.8 | 294.8 |
| Fixed order | 325.7 | 338.1 | 318.1 |
| Random | 318.3 | 330.7 | 353.0 |
| Double DQN | 308.7 ± 3.9* | 323.8 ± 4.0* | 329.0 ± 8.0* |
| Dueling DQN | 309.4 ± 4.3* | 326.8 ± 6.8 | 329.7 ± 2.6 |
| Prioritized replay | 309.7 ± 1.3 | 322.5 ± 3.6 | 333.7 ± 7.0 |
| Multi-step DQN | 310.2 ± 3.9* | 325.3 ± 5.7 | 321.5 ± 10.9 |
| Rainbow variant | 311.4 ± 2.3 | 324.4 ± 7.6 | 320.7 ± 7.8 |
| DQN | 314.0 ± 7.6 | 325.2 ± 6.7 | 332.5 ± 4.9 |
| Hundogan et al. | 316.5 ± 4.0 | 327.1 ± 1.3 | 309.6 ± 7.6 |
| Learning to Act | 318.0 ± 0.0 | 330.3 ± 0.0 | 344.0 ± 0.0 |
| FORLAPS | 318.3 ± 4.6 | 337.2 ± 4.8 | 320.3 ± 3.4 |
| Soliman et al. | 319.0 ± 6.4 | 329.1 ± 5.3 | 329.5 ± 17.1 |
| Weinzierl et al. | 320.8 ± 2.0 | 331.1 ± 2.0 | 335.9 ± 12.1 |

## Table 7: Double DQN minus the compared method [95% CI], Holm-adjusted p

| Compared with | Dynamic | p | Static | p | Unlimited | p |
|---|---|---|---|---|---|---|
| Best heuristic | 2.0 [-0.8, 4.8] | .14 | 7.9 [5.0, 10.7] | .001 | 34.4 [28.7, 40.1] | <.001 |
| Hundogan et al. | -7.8 [-12.8, -2.8] | .021 | -3.3 [-6.4, -0.3] | .070 | 19.5 [9.8, 29.1] | .006 |
| Learning to Act | -9.3 [-12.1, -6.5] | <.001 | -6.5 [-9.4, -3.6] | .003 | -15.0 [-20.7, -9.3] | .001 |
| FORLAPS | -9.6 [-15.2, -3.9] | .020 | -13.5 [-19.4, -7.5] | .003 | 8.7 [2.3, 15.1] | .035 |
| Soliman et al. | -10.3 [-18.1, -2.5] | .037 | -5.3 [-11.8, 1.2] | .093 | -0.5 [-21.3, 20.3] | .95 |
| Weinzierl et al. | -12.1 [-15.4, -8.8] | <.001 | -7.3 [-10.7, -4.0] | .002 | -6.9 [-21.6, 7.8] | .59 |

## Table 8: Controls for repeated retraining (dynamic, ten seeds)

| Training | LoS | Repeated retraining minus this | p |
|---|---|---|---|
| After round 1 | 341.7 ± 2.7 | -- | -- |
| Fixed log, 8 rounds | 319.4 ± 6.3 | -9.8 [-15.6, -4.0] | .008 |
| New logs of Random, 8 rounds | 311.5 ± 4.4 | -1.9 [-6.0, 2.3] | .33 |
| Repeated retraining, 8 rounds | 309.6 ± 3.6 | -- | -- |

## Table 9: Regret over 30 days and on the first two days after a change (changes every 3, 6, 15 days)

| Change every | 3 days | 6 days | 15 days | 3 days (first two) | 6 days (first two) | 15 days (first two) |
|---|---|---|---|---|---|---|
| Greedy | 14.7 ± 0.6 | 14.6 ± 0.7 | 16.7 ± 0.6 | 16.3 ± 0.9 | 18.1 ± 1.2 | 33.3 ± 3.2 |
| Bottleneck-first | 4.2 ± 0.8 | 3.9 ± 0.6 | 5.4 ± 0.8 | 3.2 ± 1.0 | 2.0 ± 0.6 | 0.0 ± 0.0 |
| ETC | 8.6 ± 1.4 | 17.7 ± 1.0 | 13.0 ± 4.8 | 9.6 ± 1.0 | 19.4 ± 1.3 | 34.6 ± 2.9 |
| UCB | 8.6 ± 1.4 | 17.7 ± 1.0 | 15.0 ± 3.8 | 9.6 ± 1.0 | 19.4 ± 1.3 | 34.6 ± 2.9 |
| Without replay | 8.4 ± 3.1 | 4.9 ± 2.1 | -1.8 ± 1.8 | 9.7 ± 3.3 | 10.6 ± 3.4 | 2.3 ± 6.6 |
| Proposed method | 2.5 ± 2.9 | 1.2 ± 1.0 | -2.5 ± 1.8 | 3.3 ± 3.1 | 4.1 ± 2.6 | -3.3 ± 8.5 |
| Oracle: LoS | 343.9 | 346.5 | 356.3 |  |  |  |

## Table 10: Proposed method minus the compared method over 30 days

| Compared with | Every 3 days | p | Every 6 days | p | Every 15 days | p |
|---|---|---|---|---|---|---|
| Without replay | -5.9 [-8.5, -3.2] | .002 | -3.7 [-5.1, -2.3] | <.001 | -0.6 [-1.3, 0.0] | .057 |
| Bottleneck-first | -1.7 [-3.6, 0.3] | .081 | -2.7 [-3.3, -2.1] | <.001 | -7.9 [-9.3, -6.5] | <.001 |
| Greedy | -12.1 [-14.1, -10.2] | <.001 | -13.4 [-14.4, -12.4] | <.001 | -19.2 [-20.3, -18.0] | <.001 |
| UCB | -6.1 [-8.7, -3.6] | .002 | -16.5 [-17.4, -15.6] | <.001 | -17.5 [-20.8, -14.2] | <.001 |
| Oracle | 2.5 [0.4, 4.6] | .045 | 1.2 [0.5, 1.9] | .005 | -2.5 [-3.7, -1.2] | .003 |

## Table 11: Regret over 30 days without single components

| Variant | 6 days: regret | Diff. | p | 15 days: regret | Diff. | p |
|---|---|---|---|---|---|---|
| Proposed method | 1.2 ± 1.0 | -- | -- | -2.5 ± 1.8 | -- | -- |
| Without counterfactual replay | 4.9 ± 2.1 | -3.7 [-5.1, -2.3] | <.001 | -1.8 ± 1.8 | -0.6 [-1.3, 0.0] | .057 |
| Without roster information | 11.0 ± 2.4 | -9.8 [-11.5, -8.1] | <.001 | 0.9 ± 2.6 | -3.3 [-4.2, -2.4] | <.001 |
| Retraining only at staffing changes | 3.4 ± 4.9 | -2.2 [-5.3, 0.9] | .14 | 2.7 ± 6.0 | -5.2 [-9.6, -0.8] | .053 |
| Without retraining | 21.0 ± 3.1 | -19.8 [-21.9, -17.7] | <.001 | 10.0 ± 8.2 | -12.4 [-18.5, -6.4] | .004 |

## Table 12: Generalization to new conditions: regret over 30 days, changes every 6 days

| Method | H1-H5: regret | Diff. | p | H6-H10: regret | Diff. | p | Static: regret | Diff. | p | Unlimited: regret | Diff. | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Proposed method | 7.7 ± 3.6 | -- | -- | -5.7 ± 2.2 | -- | -- | 6.3 ± 1.2 | -- | -- | 31.8 ± 4.8 | -- | -- |
| Without replay | 8.4 ± 1.1 | -0.7 | 1 | -1.2 ± 2.2 | -4.5 | <.001 | 8.3 ± 3.2 | -2.0 | .094 | 34.6 ± 4.6 | -2.8 | .13 |
| Best fixed heuristic | 4.2 ± 0.4 | 3.5 | .052 | 0.0 ± 0.0 | -5.7 | <.001 | 3.8 ± 1.1 | 2.5 | <.001 | 6.0 ± 1.4 | 25.8 | <.001 |
| Greedy | 6.5 ± 0.5 | 1.2 | 1 | 11.0 ± 1.0 | -16.8 | <.001 | 11.9 ± 1.0 | -5.6 | <.001 | (best fixed heuristic) |  |  |
| UCB | 8.1 ± 0.7 | -0.4 | 1 | 12.2 ± 0.4 | -17.9 | <.001 | 16.5 ± 1.4 | -10.2 | <.001 | 11.7 ± 1.2 | 20.1 | <.001 |
| Oracle | 0 | 7.7 | <.001 | 0 | -5.7 | <.001 | 0 | 6.3 | <.001 | 0 | 31.8 | <.001 |

## Table F1: LoS after the first and the last training round

| Mechanism (Random) | Variant | Round 1 | Round 8 | Difference [95% CI] | p |
|---|---|---|---|---|---|
| Dynamic (318.3) | DQN | 341.3 | 314.0 | -27.2 [-37.5, -17.0] | .002 |
| Dynamic (318.3) | Double DQN* | 342.1 | 308.7 | -33.4 [-37.7, -29.1] | <.001 |
| Dynamic (318.3) | Dueling DQN* | 341.7 | 309.4 | -32.2 [-34.9, -29.6] | <.001 |
| Dynamic (318.3) | Prioritized replay | 342.6 | 309.7 | -32.9 [-36.8, -29.0] | <.001 |
| Dynamic (318.3) | Multi-step DQN* | 340.9 | 310.2 | -30.7 [-35.1, -26.4] | <.001 |
| Dynamic (318.3) | Rainbow variant | 342.6 | 311.4 | -31.1 [-39.7, -22.6] | .001 |
| Static (330.7) | DQN | 348.6 | 325.2 | -23.5 [-42.6, -4.4] | .054 |
| Static (330.7) | Double DQN* | 353.9 | 323.8 | -30.1 [-34.4, -25.8] | <.001 |
| Static (330.7) | Dueling DQN | 353.8 | 326.8 | -27.0 [-36.9, -17.2] | .005 |
| Static (330.7) | Prioritized replay | 350.9 | 322.5 | -28.3 [-33.3, -23.4] | <.001 |
| Static (330.7) | Multi-step DQN | 353.5 | 325.3 | -28.2 [-35.1, -21.3] | .001 |
| Static (330.7) | Rainbow variant | 349.7 | 324.4 | -25.3 [-46.5, -4.2] | .054 |
| Unlimited (353.0) | DQN | 359.8 | 332.5 | -27.2 [-54.1, -0.3] | .096 |
| Unlimited (353.0) | Double DQN* | 370.0 | 329.0 | -40.9 [-55.5, -26.4] | <.001 |
| Unlimited (353.0) | Dueling DQN | 370.7 | 329.7 | -41.0 [-56.2, -25.7] | .007 |
| Unlimited (353.0) | Prioritized replay | 362.8 | 333.7 | -29.1 [-48.9, -9.4] | .045 |
| Unlimited (353.0) | Multi-step DQN | 337.4 | 321.5 | -15.9 [-52.4, 20.6] | .29 |
| Unlimited (353.0) | Rainbow variant | 379.4 | 320.7 | -58.7 [-76.1, -41.3] | .004 |

## Table F2: Proposed method minus the compared method with 95% CI

| Compared with | H1-H5 | H6-H10 | Static | Unlimited |
|---|---|---|---|---|
| Without replay | -0.7 [-2.8, 1.5] | -4.5 [-5.8, -3.3] | -2.0 [-4.4, 0.4] | -2.8 [-6.6, 1.0] |
| Best fixed heuristic | 3.5 [0.9, 6.1] | -5.7 [-7.3, -4.2] | 2.5 [1.5, 3.5] | 25.8 [22.8, 28.8] |
| Greedy | 1.2 [-1.5, 3.8] | -16.8 [-18.3, -15.3] | -5.6 [-6.5, -4.8] | (best fixed heuristic) |
| UCB | -0.4 [-3.2, 2.4] | -17.9 [-19.5, -16.4] | -10.2 [-11.5, -8.9] | 20.1 [16.9, 23.3] |
| Oracle | 7.7 [5.2, 10.3] | -5.7 [-7.3, -4.2] | 6.3 [5.4, 7.1] | 31.8 [28.3, 35.2] |

## Table F3: Expert rule and proposed method (unadjusted p)

| Experiment | Rule | Proposed method | Proposed minus rule [95% CI] | p |
|---|---|---|---|---|
| D0-D5, every 3 days | 0.1 ± 0.1 | 2.5 ± 2.9 | 2.5 [0.3, 4.6] | .027 |
| D0-D5, every 6 days | 0.1 ± 0.1 | 1.2 ± 1.0 | 1.1 [0.4, 1.8] | .009 |
| D0-D5, every 15 days | 0.0 ± 0.0 | -2.5 ± 1.8 | -2.5 [-3.7, -1.2] | .002 |
| H1-H5, every 6 days | 2.3 ± 0.2 | 7.7 ± 3.6 | 5.5 [2.9, 8.0] | <.001 |
| H6-H10, every 6 days | 0.0 ± 0.0 | -5.7 ± 2.2 | -5.7 [-7.3, -4.2] | <.001 |
| Static, every 6 days | 0.0 ± 0.0 | 6.3 ± 1.2 | 6.3 [5.4, 7.1] | <.001 |
| Unlimited, every 6 days | 15.5 ± 0.7 | 31.8 ± 4.8 | 16.3 [12.9, 19.7] | <.001 |

## Table F4: Analysis by day and configuration (exploratory; dynamic mechanism, ten seeds)

|  | Every 3 days | Every 6 days | Every 15 days | H6-H10 |
|---|---|---|---|---|
| Days with lower LoS than Bottleneck-first (%) | 58 | 66 | 87 | 81 |
| Days with lower LoS than Greedy (%) | 67 | 70 | 78 | 97 |
| Configurations with negative regret | D2, D3, D5 (3 of 6) | D3, D5 (2 of 5) | D1, D3 (2 of 2) | H6, H7, H8, H9, H10 (5 of 5) |
| Worst configuration: proposed method | 14.7 | 10.4 | -0.3 | -3.8 |
| Worst configuration: Bottleneck-first | 11.4 | 11.2 | 10.9 | 0.0 |
| Worst configuration: Greedy | 33.1 | 32.3 | 33.4 | 13.6 |
| Worst configuration: UCB | 16.4 | 32.1 | 21.4 | 22.2 |
| Worst configuration: ETC | 16.4 | 32.1 | 17.7 | 22.2 |
| Patient hours per day saved against Bottleneck-first | 5.9 | 10.2 | 27.9 | 19.2 |
