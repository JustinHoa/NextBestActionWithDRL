"""Batches of jobs for run_batch.py (one batch per experiment of the paper).

Each job is a dict with a unique "name", a "kind" (exp1 | ablation | adapt30), the output root "out" and an
estimated run time "est_min" that run_batch.py uses to split a batch among several computers (--part i/n).

  exp1       RQ1: six DQN variants, five published methods and the heuristics under fixed staffing (seeds 1-5)
  more_warm  starting models and heuristic tables for seeds 6-10 (needed by more_rl)
  ablation   RQ1: controls for repeated retraining (repeated / fixed log / fresh Random logs, seeds 1-10)
  exp2       RQ2-RQ4: 30-day runs with changing staffing (D0-D5, H1-H5), seeds 1-3/5
  more_rl    RQ2-RQ4: the remaining seeds up to 10
  severe     RQ4: H6-H10 (three overloaded stations), seeds 1-10
  smoke      a small version of every kind of job (a few minutes), output in results/smoke
"""
import os

EXP1_OUT, ADAPT30_OUT = "results/exp1", "results/adapt30"
EXP_ENVS = ("dynamic", "static", "unlimited")
EXP1_SEEDS = [1, 2, 3, 4, 5]
from common.exp1 import RELATED as RELATED_EXP1   # noqa: E402  (5 phương pháp, 1 / paper, như lô D)
ADAPT30_SEEDS = {"dynamic": [1, 2, 3, 4, 5], "static": [1, 2, 3], "unlimited": [1, 2, 3]}
# Thuật toán cho thực nghiệm 2–4: chọn bằng exp1.select_algo (validation dynamic, TB 5 seed) — ĐIỀN SAU ĐỢT 1, TRƯỚC đợt 2
EXP2_ALGO = "DDQN"                # D65: hạng 1 validation dynamic, thực nghiệm 1 (tables_exp1/selection.json)
EXP2_CHECK_ALGOS = ["MultiStepDQN", "Dueling"]        # hạng 2, 3 của thực nghiệm 1 (ô kiểm tra độ phụ thuộc thuật toán)
# phút ước tính / job (máy local + hệ số tốc độ Kaggle lô A; đo lại bằng lô smoke)
_ALGO_X = {"MultiStepDQN": 1.0, "DQN": 1.3, "DDQN": 1.3, "Dueling": 1.3, "PerDQN": 2.4, "Rainbow": 2.9}
_ENV_X = {"dynamic": 1.0, "static": 1.3, "unlimited": 0.8}
_REL_MIN = {"FORLAPS": 2, "LearningToAct": 2, "HundoganQL": 3, "SolimanDQN": 45, "NextBestAction": 80}


SEEDS_D66 = 10        # D66 (user chốt 2026-12-10): MỌI ô thực nghiệm 2–4 lên seed 1..10 (chốt n trước khi chạy thêm)


def adapt30_rl_plan(algo=None, check_algos=(), n_seeds=None):
    """(env, kịch bản, T, biến thể, seed, thuật toán) của mọi lần chạy RL thực nghiệm 2–4.
    n_seeds=None: kế hoạch gốc đóng băng D63/D64 (lô exp2); n_seeds=k: mọi ô dùng seed 1..k (D66)."""
    a = algo or "<EXP2_ALGO>"
    if n_seeds:
        S = list(range(1, n_seeds + 1))
        cells = ([("dynamic", "A", T, v) for T in (3, 6, 15) for v in ("full", "base")]
                 + [("dynamic", "B", 6, v) for v in ("full", "base")]
                 + [("dynamic", "A", T, v) for T in (6, 15) for v in ("purelog", "changeonly", "frozen")]
                 + [(e, "A", 6, v) for e in ("static", "unlimited") for v in ("full", "base")])
        return ([(e, sc, T, v, s, a) for e, sc, T, v in cells for s in S]
                + [("dynamic", "A", 6, "full", s, c) for c in check_algos for s in S])
    plan = []
    for T, seeds in ((3, [1, 2, 3]), (6, [1, 2, 3, 4, 5]), (15, [1, 2, 3, 4, 5])):
        plan += [("dynamic", "A", T, v, s, a) for v in ("full", "base") for s in seeds]
    plan += [("dynamic", "B", 6, v, s, a) for v in ("full", "base") for s in (1, 2, 3)]
    plan += [("dynamic", "A", T, v, s, a) for T in (6, 15) for v in ("purelog", "changeonly", "frozen") for s in (1, 2, 3)]
    plan += [(e, "A", 6, v, s, a) for e in ("static", "unlimited") for v in ("full", "base") for s in (1, 2, 3)]
    plan += [("dynamic", "A", 6, "full", s, c) for c in check_algos for s in (1, 2, 3)]
    return plan


def _exp1():
    """Đợt 1 = thực nghiệm 1 (+ bảng tra heuristic cho thực nghiệm 2). Mọi job độc lập."""
    jobs = []
    for env in EXP_ENVS:
        for algo in _ALGO_X:
            for s in EXP1_SEEDS:
                jobs.append({"name": f"exp1/dqn/{env}/{algo}/s{s}", "kind": "exp1", "task": "dqn", "env": env,
                             "algo": algo, "seed": s, "out": EXP1_OUT, "est_min": round(33 * _ALGO_X[algo] * _ENV_X[env])})
        for algo in RELATED_EXP1:
            for s in EXP1_SEEDS:
                jobs.append({"name": f"exp1/related/{env}/{algo}/s{s}", "kind": "exp1", "task": "related", "env": env,
                             "algo": algo, "seed": s, "out": EXP1_OUT,
                             "est_min": round(_REL_MIN[algo] * (1.0 if env == "unlimited" else 1.3))})
        jobs.append({"name": f"exp1/heur/{env}", "kind": "exp1", "task": "heur", "env": env, "out": EXP1_OUT, "est_min": 6})
        for s in ADAPT30_SEEDS[env]:        # bảng tra heuristic 30 ngày (chỉ cho báo cáo thực nghiệm 2)
            jobs.append({"name": f"adapt30/heur/{env}/seq{s}", "kind": "adapt30", "task": "heur", "env": env, "seq": s,
                         "out": ADAPT30_OUT, "est_min": {"dynamic": 15, "static": 25, "unlimited": 10}[env]})
    return jobs


def _rl_job(prefix, env, scen, T, v, s, a):
    base = {"changeonly": 12 if T == 6 else 6, "frozen": 3}.get(v, 50)
    return {"name": f"{prefix}/{env}/{scen}_T{T}/{v}/{a}/s{s}", "kind": "adapt30", "task": "rl", "env": env,
            "scen": scen, "T": T, "variant": v, "seed": s, "algo": a, "out": ADAPT30_OUT,
            "warm_root": EXP1_OUT, "est_min": round(base * _ALGO_X[a] * _ENV_X[env])}


def _need_algo():
    if EXP2_ALGO is None:
        raise RuntimeError("chưa chọn thuật toán: chạy report_exp1.py sau đợt 1 rồi điền batches.EXP2_ALGO")


def _exp2():
    """Đợt 2 = thực nghiệm 2–4 với thuật toán thắng ở thực nghiệm 1 (cần results/exp1/<env>/dqn/<algo>/s*/final.pth)."""
    _need_algo()
    return [_rl_job("exp2", *p) for p in adapt30_rl_plan(EXP2_ALGO, EXP2_CHECK_ALGOS)]


def _more_rl_plan():
    """D66: các lần chạy RL còn thiếu để mọi ô đủ seed 1..SEEDS_D66 (= kế hoạch 10 seed trừ kế hoạch gốc đã chạy)."""
    _need_algo()
    done = set(adapt30_rl_plan(EXP2_ALGO, EXP2_CHECK_ALGOS))
    return [p for p in adapt30_rl_plan(EXP2_ALGO, EXP2_CHECK_ALGOS, SEEDS_D66) if p not in done]


def _more_warm():
    """Đợt 3a (D66): điểm xuất phát seed mới (đúng job dqn của thực nghiệm 1, ghi results/exp1) + bảng heuristic các
    chuỗi mới. Không phụ thuộc gì. Thực nghiệm 1 vẫn báo cáo seed 1–5 (exp1.SEEDS); seed > 5 chỉ là điểm xuất phát."""
    jobs = []
    for env, a, s in sorted({(e, a, s) for e, _, _, _, s, a in _more_rl_plan() if s not in EXP1_SEEDS}):
        jobs.append({"name": f"exp1/dqn/{env}/{a}/s{s}", "kind": "exp1", "task": "dqn", "env": env, "algo": a,
                     "seed": s, "out": EXP1_OUT, "est_min": round(33 * _ALGO_X[a] * _ENV_X[env])})
    for env, s in sorted({(e, s) for e, _, _, _, s, _ in _more_rl_plan() if s not in ADAPT30_SEEDS[e]}):
        jobs.append({"name": f"adapt30/heur/{env}/seq{s}", "kind": "adapt30", "task": "heur", "env": env, "seq": s,
                     "out": ADAPT30_OUT, "est_min": {"dynamic": 15, "static": 25, "unlimited": 10}[env]})
    return jobs


def _more_rl():
    """Đợt 3b (D66): mọi lần chạy 30 ngày còn thiếu (cần mô hình seed 4–10 từ đợt 1 + đợt 3a)."""
    return [_rl_job("exp2", *p) for p in _more_rl_plan()]


def _ablation():
    """Đợt 4 (R2-4): học lặp / log cố định / log Random mới, DDQN dynamic, seed 1–10. Cùng est_min -> split() đặt ba
    nhánh của một seed vào cùng một phần (cùng máy)."""
    from common import exp1_ablation as X
    return [{"name": f"ablation/{X.ENV}/{X.ALGO}/{arm}/s{s}", "kind": "ablation", "arm": arm, "env": X.ENV, "algo": X.ALGO,
             "seed": s, "out": X.OUT, "est_min": 17} for arm in X.ARMS for s in X.SEEDS]


def severe_rl_plan():
    """D71: kịch bản C (ba trạm cùng tải > 1.5), cùng biến thể / seed / thuật toán với ô B_T6."""
    _need_algo()
    return [("dynamic", "C", 6, v, s, EXP2_ALGO) for v in ("full", "base") for s in range(1, SEEDS_D66 + 1)]


def _severe():
    """Đợt 5 (D71): 20 lần chạy RL 30 ngày + 10 bảng heuristic. Dùng lại mô hình thực nghiệm 1 (DDQN dynamic seed 1–10)."""
    return ([_rl_job("severe", *p) for p in severe_rl_plan()]
            + [{"name": f"severe/heur/dynamic/seq{s}", "kind": "adapt30", "task": "heur", "env": "dynamic", "scen": "C",
                "seq": s, "out": ADAPT30_OUT, "est_min": 10} for s in range(1, SEEDS_D66 + 1)])


def _smoke_all():
    """Đợt 0: bản nhỏ của mọi loại job (đúng code đường chạy thật) + đo tốc độ. Thư mục riêng results/smoke."""
    out, jobs = "results/smoke", []
    q = {"gens": 2, "eps": 30, "val_seeds": [800_001], "test_seeds": [900_001, 900_002]}
    for env in EXP_ENVS:
        jobs.append({"name": f"smoke/dqn/{env}/MultiStepDQN", "kind": "exp1", "task": "dqn", "env": env,
                     "algo": "MultiStepDQN", "seed": 1, "quick": q, "out": out, "est_min": 2})
        jobs.append({"name": f"smoke/heur/{env}", "kind": "exp1", "task": "heur", "env": env, "out": out,
                     "quick": q, "est_min": 2})
        jobs.append({"name": f"smoke/related/{env}/FORLAPS", "kind": "exp1", "task": "related", "env": env,
                     "algo": "FORLAPS", "seed": 1, "out": out, "est_min": 2,
                     "quick": {**q, "log_seeds": [700_001, 700_002], "method": {"n_copies": 3}}})
        jobs.append({"name": f"smoke/adapt30heur/{env}", "kind": "adapt30", "task": "heur", "env": env, "seq": 1,
                     "cfgs": ["Bmid", "B3p"], "days": 2, "out": out, "est_min": 2})
        jobs.append({"name": f"smoke/rl/{env}", "kind": "adapt30", "task": "rl", "env": env, "scen": "A", "T": 1,
                     "variant": "full", "seed": 2, "algo": "MultiStepDQN", "days": 3, "eps": 100,
                     "warm_if_missing": (1, 100), "warm_root": out, "out": out, "est_min": 2})
    jobs.append({"name": "smoke/dqn/dynamic/Rainbow", "kind": "exp1", "task": "dqn", "env": "dynamic", "algo": "Rainbow",
                 "seed": 1, "quick": q, "out": out, "est_min": 3})
    jobs.append({"name": "smoke/related/dynamic/NextBestAction", "kind": "exp1", "task": "related", "env": "dynamic",
                 "algo": "NextBestAction", "seed": 1, "out": out, "est_min": 3,
                 "quick": {**q, "log_seeds": [700_001, 700_002], "method": {"max_epochs": 2}}})
    return jobs

BATCHES = {"exp1": _exp1, "more_warm": _more_warm, "ablation": _ablation, "exp2": _exp2, "more_rl": _more_rl,
           "severe": _severe, "smoke": _smoke_all}


def get_batch(name):
    if name not in BATCHES:
        raise KeyError(f"không có lô '{name}'; có: {list(BATCHES)}")
    jobs = BATCHES[name]()
    names = [j["name"] for j in jobs]
    assert len(names) == len(set(names)), "tên job trùng"
    return jobs


def split(jobs, n_parts):
    """Chia lô thành n phần cân bằng theo est_min (gán job dài nhất trước vào phần đang nhẹ nhất); tất định."""
    parts = [[] for _ in range(n_parts)]
    load = [0.0] * n_parts
    for j in sorted(jobs, key=lambda j: (-j.get("est_min", 1), j["name"])):
        k = min(range(n_parts), key=lambda i: (load[i], i))
        parts[k].append(j)
        load[k] += j.get("est_min", 1)
    return parts, load
