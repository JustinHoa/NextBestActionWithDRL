"""D64 — Thực nghiệm 1 (RQ1): giai đoạn khởi động — chỉ học từ log, nhân sự cố định.

Câu hỏi: chỉ học từ log, chính sách RL có cạnh tranh được với heuristic và các phương pháp đã công bố không? Học từ log
MỘT lần (như các nghiên cứu trước) có đủ không, hay phải học lặp lại? Thuật toán DQN nào hợp nhất với khung này?

Thiết lập: cấu hình Bmid, N = 200/ngày, 3 môi trường hàng chờ (dynamic, static, unlimited), APIN_V2=1.
  - 6 DQN × 5 seed: 8 thế hệ iteration training từ log (adapt30.warmstart): thế hệ 0 = log Random, mỗi thế hệ học
    1500 episode từ log thế hệ trước rồi triển khai 1 ngày. Đánh giá thế hệ 1 (= học 1 lần từ log Random) và thế hệ 8
    (repeated retraining). Không chọn checkpoint. Thế hệ 8 = điểm xuất phát của thực nghiệm 2 (cùng thuật toán, seed).
  - 6 heuristic: Greedy, LabFirstGreedy, FixedOrder, ResultsFirstFixedOrder, BottleneckFirstFO (roster-aware), Random.
  - 5 phương pháp đã công bố (1 / paper) × 5 seed (common/baseline_runner.py): học từ 20 ngày log Random của CHÍNH môi trường đó.
  Đánh giá: 5 ngày VALIDATION_SEEDS (chọn thuật toán) + 20 ngày TEST_SEEDS (chỉ báo cáo), cùng ngày cho mọi phương pháp.
Quy tắc chọn (đặt trước): thuật toán có LoS validation TB 5 seed (thế hệ 8) thấp nhất ở dynamic -> thực nghiệm 2.
"""
import json
import os

import numpy as np

from common import adapt30 as A
from common import experiment_seeds as ES
from common import registry as R

OUT = "results/exp1"
CFG = "Bmid"
N = 200
DQNS = list(R.LEARNING_ALGOS)
HEURS = ["Greedy", "LabFirstGreedy", "FixedOrder", "ResultsFirstFixedOrder", "BottleneckFirstFO", "Random"]
RELATED = ["FORLAPS", "LearningToAct", "HundoganQL", "SolimanDQN", "NextBestAction"]    # 1 phương pháp / paper (như lô D)
SEEDS = [1, 2, 3, 4, 5]
SELECT_ENV = "dynamic"


def _eval(env, agent, val_seeds, test_seeds):
    v = R.evaluate_on_days(env, agent, val_seeds, N)
    t = R.evaluate_on_days(env, agent, test_seeds, N)
    return {"val": v["mean_los"], "val_days": v["day_means"], "test": t["mean_los"], "test_days": t["day_means"],
            "test_wait": t["mean_wait"]}, t["los"]


def run_dqn(env, algo, seed, out=OUT, gens=A.WARM_GENS, eps=A.WARM_EPS, val_seeds=None, test_seeds=None,
            verbose=True):
    """Huấn luyện + đánh giá thế hệ 1 và thế hệ cuối. Kết quả: <out>/<env>/dqn/<algo>/s<seed>/eval.json."""
    od = A.warm_dir(env, seed, out, algo)
    ep = os.path.join(od, "eval.json")
    if os.path.exists(ep):
        return json.load(open(ep))
    final = A.warmstart(env, seed, out, gens=gens, eps_per_gen=eps, verbose=verbose, algo=algo, keep_gens=(1,))
    A.set_config(env, CFG)
    vs, ts = list(val_seeds or ES.VALIDATION_SEEDS), list(test_seeds or ES.TEST_SEEDS)
    res = {"env": env, "algo": algo, "seed": seed, "cfg": CFG, "gens": gens, "eps_per_gen": eps,
           "history": json.load(open(os.path.join(od, "history.json")))}
    for tag, path in (("gen1", os.path.join(od, "gen1.pth") if gens > 1 else final), ("final", final)):
        ag = R.make_agent(env, algo, seed=seed)
        ag.load(path)
        res[tag], los = _eval(env, ag, vs, ts)
        np.save(os.path.join(od, f"test_los_{tag}.npy"), los)
    A._dump_atomic(res, ep)
    return res


def run_heuristics(env, out=OUT, val_seeds=None, test_seeds=None):
    """6 heuristic (tất định, không seed huấn luyện). Kết quả: <out>/<env>/heur/<tên>.json."""
    A.set_config(env, CFG)
    vs, ts = list(val_seeds or ES.VALIDATION_SEEDS), list(test_seeds or ES.TEST_SEEDS)
    res = {}
    for h in HEURS:
        p = os.path.join(out, env, "heur", f"{h}.json")
        if not os.path.exists(p):
            ag = None if h == "Random" else A.heuristic(env, h, CFG)
            r, los = _eval(env, ag, vs, ts)
            A._dump_atomic({"env": env, "algo": h, "cfg": CFG, **r}, p)
            np.save(p.replace(".json", "_test_los.npy"), los)
        res[h] = json.load(open(p))
    return res


def run_related(env, algo, seed, out=OUT, val_seeds=None, test_seeds=None, log_seeds=None, quick=None, verbose=True):
    """Phương pháp đã công bố: học từ log Random của chính môi trường (thư mục log riêng của job, xóa sau khi học)."""
    import shutil
    from common.baseline_runner import run_baseline
    A.set_config(env, CFG)
    root = os.path.join(out, env, "related")
    log_root = os.path.join(out, "_logs", f"{env}_{algo}_s{seed}")
    prog = run_baseline(env, algo, seed, N, out_root=root, val_seeds=val_seeds, test_seeds=test_seeds,
                        log_seeds=log_seeds, quick=quick, verbose=verbose, log_root=log_root, any_env=True)
    shutil.rmtree(log_root, ignore_errors=True)
    return prog


def related_dir(env, algo, seed, out=OUT):
    from common.pipeline import run_dir
    return run_dir(env, algo, seed, N, os.path.join(out, env, "related"))


def select_algo(out=OUT, env=SELECT_ENV, seeds=SEEDS):
    """Quy tắc chọn đặt trước: LoS validation TB các seed (thế hệ cuối) thấp nhất ở `env`. Trả về (xếp hạng, thiếu)."""
    score, missing = {}, []
    for a in DQNS:
        v = []
        for s in seeds:
            p = os.path.join(A.warm_dir(env, s, out, a), "eval.json")
            if os.path.exists(p):
                v.append(json.load(open(p))["final"]["val"])
            else:
                missing.append((a, s))
        if v:
            score[a] = float(np.mean(v))
    return sorted(score.items(), key=lambda x: x[1]), missing


def run_job(job):
    A._check_v2()
    out, t = job.get("out", OUT), job["task"]
    q = job.get("quick", {})
    kw = {"val_seeds": q.get("val_seeds"), "test_seeds": q.get("test_seeds")}
    if t == "dqn":
        r = run_dqn(job["env"], job["algo"], job["seed"], out, gens=q.get("gens", A.WARM_GENS),
                    eps=q.get("eps", A.WARM_EPS), **kw)
        return {"final": {"val_los": r["final"]["val"], "test_los": r["final"]["test"]}}
    if t == "heur":
        r = run_heuristics(job["env"], out, **kw)
        return {"final": {h: v["val"] for h, v in r.items()}}
    if t == "related":
        return run_related(job["env"], job["algo"], job["seed"], out, log_seeds=q.get("log_seeds"),
                           quick=q.get("method"), **kw)
    raise ValueError(t)
