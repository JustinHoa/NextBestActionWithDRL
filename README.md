# Constraint-Aware Deep Reinforcement Learning for Next Best Action Orchestration in Business Processes

This repository contains the code, the stored results and the scripts of the paper. With it you can

1. **look at the results** of all experiments (RQ1 to RQ4) without running anything,
2. **check the numbers** of every result table and figure of the paper from the stored results (about 30 seconds),
3. **run the experiments again** from scratch.

The method recommends which station a patient of a health check-up should visit next. It is trained only on the
event logs of past days, retrained every night on the new log, and uses the staff roster to replay the logged days
under the staffing of the next day (counterfactual log replay). A discrete-event simulation (SimPy) takes the role of
the hospital: it executes the deployed policy, records the log and measures the length of stay (LoS).

## Contents

```
reproduce_tables.py   result tables and figures of the paper from the stored results
run_batch.py          runs the experiments (one batch per experiment)
results/              stored results of all seeds (JSON, about 3 MB)
  exp1/                 RQ1: fixed staffing
  ablation/             RQ1: controls for repeated retraining
  adapt30/              RQ2-RQ4: 30 days with changing staffing
reproduced/           output of reproduce_tables.py: tables.md and Figures 4-6
common/               experiments, training pipeline, counterfactual replay, environments for training
simulation/           simulation of the check-up (unlimited, static and dynamic queue mechanism)
agents/, networks/    DQN variants, heuristics and the published methods used for comparison
data/raw/             activities, service times and the staffing configurations D0-D5 and H1-H10
tests/                tests of the simulation, the environments, the baselines and the experiment code
```

## 1. Look at the results

Open [reproduced/tables.md](reproduced/tables.md). It contains all result tables of the paper, computed from the
files in `results/`.

| Paper | Research question | Stored results |
|---|---|---|
| Tables 6 and 7, Figure 4, Table F1 | RQ1: learning from logs under fixed staffing | `results/exp1/<mechanism>/` |
| Table 8, Figure 4 | RQ1: controls for repeated retraining | `results/ablation/dynamic/` |
| Tables 9 and 10, Figure 5, Tables F3 and F4 | RQ2: adaptation to changing staffing (D0-D5) | `results/adapt30/dynamic/A_T3`, `A_T6`, `A_T15` |
| Table 11, Figure 6 | RQ3: contribution of each component | `results/adapt30/dynamic/A_T6`, `A_T15` |
| Table 12, Tables F2 to F4 | RQ4: generalization to H1-H5, H6-H10 and to the static and unlimited mechanisms | `results/adapt30/dynamic/B_T6`, `C_T6`, `results/adapt30/static/`, `results/adapt30/unlimited/` |

Each run of a learned method has one folder per seed (`s1` to `s10`). In RQ1, `eval.json` contains the LoS on the
test days and `history.json` the validation LoS after each training round. In the 30-day runs, `history.json` contains
the LoS of every day. The heuristics are deterministic and are stored once per mechanism (`exp1/<mechanism>/heur/`)
or once per staffing sequence (`adapt30/<mechanism>/heur/seq<k>.json`).

## 2. Check the numbers

The stored results were obtained with Python 3.12.

```bash
pip install -r requirements.txt
python reproduce_tables.py --figures
```

The script reads `results/`, runs no simulation and no training, and writes `reproduced/tables.md` and Figures 4 to 6
as PDF files. The figures contain the same data as in the paper, with a simpler layout. The unit of analysis is the
seed (mean over its test days); differences are tested with t-tests on the seed means, with 95% confidence intervals
and Holm correction within the families described in the paper.

## 3. Run the experiments again

Each experiment is a batch of independent jobs. Run the batches in this order, because the 30-day runs start from
the models trained in `exp1` and `more_warm`:

| Batch | Experiment | Jobs | Estimated CPU time |
|---|---|---|---|
| `smoke` | small version of every kind of job, to check the installation | 17 | 10 min |
| `exp1` | RQ1: six DQN variants, five published methods and the heuristics, seeds 1-5 | 179 | 130 h |
| `more_warm` | RQ1: seeds 6-10 of the variants used later (starting models for the 30-day runs) | 44 | 23 h |
| `ablation` | RQ1: repeated retraining, one fixed log, fresh Random logs, seeds 1-10 | 30 | 9 h |
| `exp2` | RQ2-RQ4: 30-day runs, D0-D5 and H1-H5, first seeds | 68 | 62 h |
| `more_rl` | RQ2-RQ4: the remaining seeds up to 10 | 132 | 116 h |
| `severe` | RQ4: H6-H10, seeds 1-10 | 30 | 23 h |

Finished jobs are skipped, so first move the stored results away, for example `mv results results_paper`. Then:

```bash
python run_batch.py --batch smoke                 # about 10 minutes; output in results/smoke/
python run_batch.py --batch exp1 --list           # jobs and estimated run time
python run_batch.py --batch exp1 --part 1/8       # part 1 of 8, e.g. one part per computer
python reproduce_tables.py                        # tables from your own results
```

- `--part i/n` divides a batch into `n` parts of about the same run time. Each part writes into `results/`; put the
  results of all parts together before the next batch.
- An interrupted batch is resumed with the same command.
- Failing jobs are logged with their traceback in `batch_logs/`; the batch continues with the next job.

Results can differ slightly between computers because of floating-point arithmetic. The stored results were obtained
with Python 3.12, PyTorch 2.10, SimPy 4.1.1, NumPy 1.26.4 and SciPy 1.17.1.

## Names in the paper and in the code

| Paper | Code |
|---|---|
| Staffing D0, D1, D2, D3, D4, D5 | `base`, `Bmid`, `B2_strong`, `B3p`, `B4_gus`, `B5_multi` |
| Staffing H1 to H5 | `N1_endo`, `N2_endo_xray`, `N3_exam`, `N4_lab`, `N5_mild` |
| Staffing H6 to H10 | `N6_endo_spiro_dexa`, `N7_eye_endo_gus`, `N8_endo_ecg_card`, `N9_eye_spiro_card`, `N10_ecg_gus_dexa` |
| Schedules over D0-D5 / H1-H5 / H6-H10; change every T days | scenarios `A` / `B` / `C`; `_T<T>` |
| Proposed method; without counterfactual replay | `full`; `base` |
| Without roster information; retraining only at staffing changes; without retraining | `purelog`; `changeonly`; `frozen` |
| Double DQN, Dueling DQN, Prioritized replay, Multi-step DQN, Rainbow variant, DQN | `DDQN`, `Dueling`, `PerDQN`, `MultiStepDQN`, `Rainbow`, `DQN` |
| Fixed order, Bottleneck-first, Results-first, Lab-first greedy | `FixedOrder`, `BottleneckFirstFO`, `ResultsFirstFixedOrder`, `LabFirstGreedy` |
| Hundogan et al., Soliman et al., Weinzierl et al. | `HundoganQL`, `SolimanDQN`, `NextBestAction` |

## The simulated process

The check-up consists of 21 clinical and paraclinical activities. Precedence rules define which activities a patient
may do next; the learned policy chooses only among these (invalid action masking). Three queue mechanisms are used:
**unlimited** (no queue limit), **static** (fixed queue capacity per station) and **dynamic** (when the queues are
full, the capacity of the station with the shortest expected wait is temporarily extended).

<img src="figures/General_Health_Check_Up_BPMN.png" width="70%">

## Tests

Each test is a script that prints `PASS` or `FAIL` for each check and an overall result at the end, for example:

```bash
python -I tests/test_dynamic_vs_sim.py
```

`tests/test_exp1.py` and `tests/test_adapt30.py` take about 10 minutes each; the other tests take from a few seconds
to a few minutes.
