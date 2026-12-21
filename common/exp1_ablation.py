"""R2-4 — Đối chứng cho học lặp (thực nghiệm 1): lợi ích đến từ LOG MỚI hay chỉ từ việc HỌC LÂU HƠN?

Ba nhánh giống hệt nhau (seed, mô hình khởi tạo, bộ nhớ replay, lr, lịch ε, số episode, reward), CHỈ khác log để học:
  iterative     thế hệ g học từ log ngày g−1 do chính sách thế hệ g−1 điều phối (= adapt30.warmstart, phương pháp đề xuất)
  fixed         mọi thế hệ học từ log Random của ngày 0 (đối chứng reviewer yêu cầu)
  fresh_random  thế hệ g học từ log Random của ngày g−1 (cùng bệnh nhân với nhánh iterative, khác người điều phối)
Thế hệ 1 của ba nhánh trùng nhau từng bit (cùng log Random ngày 0). Không chọn checkpoint.

Đo: mỗi thế hệ trên 5 ngày VALIDATION_SEEDS (đường học); thế hệ 1 + thế hệ cuối trên 20 ngày TEST_SEEDS.
So sánh định trước (report_ablation.py): chính = iterative − fixed, phụ = iterative − fresh_random; t ghép cặp theo seed, Holm.
Kết quả: <out>/<env>/<arm>/<algo>/s<seed>/{result.json, final.pth, test_los_final.npy}
"""
import hashlib
import json
import os
import shutil
import time

import numpy as np
import torch

from common import adapt30 as A
from common import experiment_seeds as ES
from common import registry as R

OUT = "results/ablation"
ARMS = ("iterative", "fixed", "fresh_random")
SEEDS = list(range(1, 11))
ENV, ALGO, CFG, N = "dynamic", "DDQN", "Bmid", 200
EPS0, EPS_MIN = 0.3, 0.05                     # như adapt30.warmstart (test so khớp từng bit)


def run_dir(arm, seed, env=ENV, algo=ALGO, out=OUT):
    return os.path.join(out, env, arm, algo, f"s{seed}")


def weights_sha(agent):
    h = hashlib.sha256()
    for k, v in sorted(agent.qnetwork_local.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def _arr(log):
    return log.replace(".csv", "_arrivals.csv")


def _remove(log):
    for f in (log, _arr(log)):
        if os.path.exists(f):
            os.remove(f)


def run_arm(arm, seed, env=ENV, algo=ALGO, out=OUT, gens=A.WARM_GENS, eps=A.WARM_EPS, val_seeds=None, test_seeds=None,
            verbose=True):
    if arm not in ARMS:
        raise ValueError(arm)
    od = run_dir(arm, seed, env, algo, out)
    rp = os.path.join(od, "result.json")
    if os.path.exists(rp):
        return json.load(open(rp))
    vs, ts = list(val_seeds or ES.VALIDATION_SEEDS), list(test_seeds or ES.TEST_SEEDS)
    shutil.rmtree(od, ignore_errors=True)
    os.makedirs(od)
    A.set_config(env, CFG)
    A._seed_all(1000 + seed)
    agent = A.new_agent(env, seed, algo)
    e_now, decay = EPS0, (EPS_MIN / EPS0) ** (1.0 / (gens * eps))
    t0 = time.time()

    def make_log(day, policy):
        p = os.path.join(od, f"q_day{day}.csv")
        d = R.simulate_day(env, policy, ES.datagen_seed(seed, day), N, queue_log_path=p)
        return p, float(np.mean(d["los"]))

    log, log_los = make_log(0, None)
    hist, gen1 = [], None
    for g in range(1, gens + 1):
        rec = {"gen": g, "log_day": 0 if arm == "fixed" else g - 1,
               "log_policy": "Random" if g == 1 or arm != "iterative" else f"gen{g - 1}",
               "log_los": log_los, "log_sha": _sha(log), "arrivals_sha": _sha(_arr(log))}
        with A._quiet():
            e = A.train_env(env, log)
        e_now = A.train(agent, env, e, eps, e_now, decay, EPS_MIN)
        rec.update(eps_end=e_now, weights=weights_sha(agent),
                   val=R.evaluate_on_days(env, agent, vs, N)["mean_los"], minutes=round((time.time() - t0) / 60, 2))
        hist.append(rec)
        if g == 1:
            gen1 = R.evaluate_on_days(env, agent, ts, N)
        if g < gens and arm != "fixed":
            _remove(log)
            log, log_los = make_log(g, agent if arm == "iterative" else None)
        if verbose:
            print(f"[{arm} {env} {algo} s{seed}] thế hệ {g}: validation {rec['val']:.1f} | {rec['minutes']:.1f} phút", flush=True)
    _remove(log)
    agent.save(os.path.join(od, "final.pth"))
    fin = R.evaluate_on_days(env, agent, ts, N)
    np.save(os.path.join(od, "test_los_final.npy"), fin["los"])
    from common import pipeline as P
    res = {"arm": arm, "env": env, "algo": algo, "seed": seed, "cfg": CFG, "gens": gens, "eps_per_gen": eps, "lr": A.LR,
           "eps0": EPS0, "eps_min": EPS_MIN, "val_seeds": vs, "test_seeds": ts, "history": hist,
           "gen1": {"test": gen1["mean_los"], "test_days": gen1["day_means"]},
           "final": {"val": hist[-1]["val"], "test": fin["mean_los"], "test_days": fin["day_means"]},
           "commit": P._git_commit(), "torch": torch.__version__, "minutes": round((time.time() - t0) / 60, 2)}
    A._dump_atomic(res, rp)
    return res


def run_job(job):
    q = job.get("quick", {})
    r = run_arm(job["arm"], job["seed"], job["env"], job["algo"], job["out"], gens=q.get("gens", A.WARM_GENS),
                eps=q.get("eps", A.WARM_EPS), val_seeds=q.get("val_seeds"), test_seeds=q.get("test_seeds"))
    return {"final": {"val_los": r["final"]["val"], "test_los": r["final"]["test"]}}
