"""Bước D — đưa mọi baseline vào cùng quy trình đánh giá với DQN (REVISION_NOTES §2, D16–D18).

Ba nhóm:
  * Heuristic (FixedOrder, Greedy, LabFirstGreedy, Random) và tối ưu hóa (RollingHorizon, batch tùy chọn D18):
    không huấn luyện, chạy ở mọi môi trường; kết quả không phụ thuộc seed train -> một lần chạy (seed_0).
  * Baseline học (FORLAPS, LearningToAct, HundoganQL/SARSA, SolimanQL/DQN, NextBestAction): chỉ môi trường unlimited
    (Table 5). Học từ log Random 20 ngày (BASELINE_LOG_SEEDS, tách khỏi validation/test); bước chọn của từng phương pháp
    (Hundogan tinh chỉnh + 3 agent, Soliman 3 agent, NBA chọn k) dùng ngày VALIDATION; seed train điều khiển phần ngẫu
    nhiên của huấn luyện (cùng nhóm seed 1–5 với DQN).
Mọi phương pháp được đánh giá trên ĐÚNG các ngày test của DQN (CRN -> so sánh cặp từng bệnh nhân).

Kết quả: results/<env>/<algo>/N<n>/seed_<k>/ cùng định dạng với common/pipeline.py:
  config.json, progress.json, validation.csv, test.csv (gen = 0, is_final = 1), test_los_final.npy, models/
"""
import json
import os
import time

import numpy as np

from common import experiment_seeds as ES
from common import registry as R
from common.pipeline import _append_csv, _git_commit, _write_json, run_dir

LEARNED_BASELINES = ["FORLAPS", "LearningToAct", "HundoganQL", "HundoganSARSA", "SolimanQL", "SolimanDQN",
                     "NextBestAction"]
FIXED_POLICIES = R.HEURISTIC_ALGOS + R.OPTIM_ALGOS
BASELINE_ALGOS = FIXED_POLICIES + LEARNED_BASELINES


def baseline_log_dir(num_patients, log_root=None):
    return os.path.join(log_root or os.path.join("data", "baseline_logs"), f"N{num_patients}")


def train_learned(algo, train_seed, num_patients, validate, log_seeds=None, quick=None, verbose=True, log_root=None,
                  env="unlimited"):
    """Huấn luyện 1 baseline học. `quick` (chỉ cho test) thu nhỏ ngân sách: dict tham số truyền thẳng."""
    from common.baseline_data import load_baseline_cases
    quick = quick or {}
    cases = load_baseline_cases(baseline_log_dir(num_patients, log_root), seeds=log_seeds, num_patients=num_patients,
                                verbose=verbose, env=env)
    if algo == "FORLAPS":
        from agents.forlaps import ForlapsAgent
        ag = ForlapsAgent(seed=train_seed)
        ag.train(cases, verbose=verbose, **quick)
    elif algo == "LearningToAct":
        from agents.learning_to_act_agent import LearningToActAgent
        ag = LearningToActAgent(seed=train_seed)
        ag.train(cases, verbose=verbose, **quick)
    elif algo in ("HundoganQL", "HundoganSARSA"):
        from agents.hundogan_agent import tune_and_train
        ag = tune_and_train(cases, algo[len("Hundogan"):], validate, seed=train_seed, verbose=verbose, **quick)
    elif algo in ("SolimanQL", "SolimanDQN"):
        from agents.soliman_dqn_agent import train_soliman
        ag = train_soliman(cases, algo[len("Soliman"):], validate, seed=train_seed, verbose=verbose, **quick)
    elif algo == "NextBestAction":
        from agents.next_best_action_agent import train_nba
        ag = train_nba(cases, validate, seed=train_seed, verbose=verbose, **quick)
    else:
        raise ValueError(algo)
    return ag, len(cases)


def _jsonable(x):
    try:
        json.dumps(x)
        return x
    except TypeError:
        if isinstance(x, dict):
            return {str(k): _jsonable(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_jsonable(v) for v in x]
        if isinstance(x, np.generic):
            return x.item()
        return str(x)


def run_baseline(env_key: str, algo: str, train_seed: int = 0, num_patients: int = 200, out_root: str = "results",
                 val_seeds=None, test_seeds=None, log_seeds=None, quick=None, verbose: bool = True,
                 log_root=None, any_env: bool = False) -> dict:
    """any_env (D63, thực nghiệm 1): cho phép baseline học ở dynamic/static — học từ log Random của CHÍNH môi trường
    đó (chỉ dùng hồ sơ bệnh nhân + hoạt động đã làm, chọn trong mask của môi trường)."""
    assert algo in BASELINE_ALGOS, f"{algo} không phải baseline ({BASELINE_ALGOS})"
    val_seeds = list(ES.VALIDATION_SEEDS if val_seeds is None else val_seeds)
    test_seeds = list(ES.TEST_SEEDS if test_seeds is None else test_seeds)
    log_seeds = list(ES.BASELINE_LOG_SEEDS if log_seeds is None else log_seeds)
    assert not set(val_seeds) & set(test_seeds), "seed validation trùng seed test"
    learned = algo in LEARNED_BASELINES
    if learned:
        assert env_key == "unlimited" or any_env, "baseline học chỉ chạy ở môi trường unlimited (Table 5)"
        assert not set(log_seeds) & (set(val_seeds) | set(test_seeds)), "seed log baseline trùng validation/test"
    else:
        train_seed = 0      # không huấn luyện: kết quả không phụ thuộc seed train

    d = run_dir(env_key, algo, train_seed, num_patients, out_root)
    os.makedirs(os.path.join(d, "models"), exist_ok=True)
    config = {"pipeline_version": 1, "kind": "learned_baseline" if learned else "fixed_policy", "env": env_key,
              "algo": algo, "train_seed": train_seed, "num_patients": num_patients, "validation_seeds": val_seeds,
              "test_seeds": test_seeds, "baseline_log_seeds": log_seeds if learned else [],
              "quick": quick or {}, "selection": "method-internal selection on validation days; test only reported"}
    cfg_path, prog_path = os.path.join(d, "config.json"), os.path.join(d, "progress.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            old = {k: v for k, v in json.load(f).items() if k not in ("git_commit", "created")}
        if old != json.loads(json.dumps(config)):
            raise RuntimeError(f"{cfg_path} có cấu hình khác lần chạy này — đổi out_root hoặc xoá thư mục cũ")
        prog = {}
        if os.path.exists(prog_path):
            with open(prog_path, encoding="utf-8") as f:
                prog = json.load(f)
        if prog.get("final"):
            if verbose:
                print(f"[{env_key}/{algo}/seed {train_seed}] đã xong (test {prog['final']['test_los']:.2f}) -> bỏ qua")
            return prog
    else:
        _write_json(cfg_path, {**config, "git_commit": _git_commit(), "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    for f_ in ("validation.csv", "test.csv"):
        if os.path.exists(os.path.join(d, f_)):
            os.remove(os.path.join(d, f_))

    t0 = time.time()
    info = {}
    if learned:
        validate = lambda ag: R.evaluate_on_days(env_key, ag, val_seeds, num_patients)["mean_los"]
        agent, n_cases = train_learned(algo, train_seed, num_patients, validate, log_seeds, quick, verbose, log_root,
                                       env=env_key)
        info = {"n_train_cases": n_cases, **_jsonable(getattr(agent, "info", {}) or {})}
        agent.save(os.path.join(d, "models", "final.pkl"))
    else:
        agent = R.make_agent(env_key, algo)
    train_min = (time.time() - t0) / 60

    ev_val = R.evaluate_on_days(env_key, agent, val_seeds, num_patients)
    _append_csv(os.path.join(d, "validation.csv"), ["gen", "episode", "val_mean_los"] + [f"val_{x}" for x in val_seeds],
                [[0, 0, f"{ev_val['mean_los']:.4f}"] + [f"{x:.4f}" for x in ev_val["day_means"]]])
    ev = R.evaluate_on_days(env_key, agent, test_seeds, num_patients)
    np.save(os.path.join(d, "test_los_final.npy"), ev["los"])
    _append_csv(os.path.join(d, "test.csv"), ["gen", "is_final", "day_seed", "mean_los"],
                [[0, 1, sd, f"{m:.4f}"] for sd, m in zip(test_seeds, ev["day_means"])])
    prog = {"final": {"val_los": ev_val["mean_los"], "test_los": ev["mean_los"], "train_minutes": round(train_min, 2),
                      "total_minutes": round((time.time() - t0) / 60, 2), "info": info}}
    _write_json(prog_path, prog)
    if verbose:
        print(f"[{env_key}/{algo}/seed {train_seed}] XONG: val {ev_val['mean_los']:.2f} | test {ev['mean_los']:.2f} | "
              f"{(time.time() - t0) / 60:.1f} phút")
    return prog
