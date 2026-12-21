"""D63 — Kịch bản 30 ngày đổi nhân sự: RL học lại từ log mỗi đêm (repeated retraining) + dựng lại log phản thực tế.

Khung bài toán: bệnh viện chỉ có log; simulator = bệnh viện thật (chỉ dùng để triển khai / đánh giá, không để huấn luyện).
Cần APIN_V2=1 (đặt TRƯỚC khi import common.env_common).

Kịch bản
  - Cấu hình nhân sự đổi mỗi T ngày, xoay vòng theo danh sách cố định (data/raw/staffing/*.json):
      A (thiết kế): T=3, 6 -> 6 cấu hình CFG_A6; T=15 -> 4 cấu hình CFG_A4 (thực tế 2 khối Bmid, B3p)
      B (cấu hình mới, chưa dùng khi thiết kế): T=6 -> 5 cấu hình CFG_B
      C (D71, tổ hợp mới: ba trạm cùng tải > 1.5): T=6 -> 5 cấu hình CFG_C; thêm SAU khi đã có kết quả A và B
    Ngày 0 = Bmid (cấu hình của điểm xuất phát).
  - Số bệnh nhân/ngày ~ Normal(200, 25) làm tròn, cắt [150, 260]; đúng 2 ngày đông N ∈ [280, 310].
    Mỗi chuỗi test `seq` (1..5) có lịch N + seed từng ngày riêng; seq 0 = chuỗi dev dùng khi thiết kế (không báo cáo).
    Lần chạy RL seed s được đánh giá trên chuỗi seq = s; baseline tất định chạy trên đúng chuỗi đó.

Phương pháp (biến thể RL, cùng điểm xuất phát / siêu tham số)
  full        mỗi đêm học 1500 episode từ log hôm nay trong env dùng nhân sự NGÀY MAI; đêm trước ngày đổi cấu hình:
              xóa replay buffer + dựng lại log hôm nay dưới nhân sự mới (common/cf_replay.py) rồi học trên log đó
  base        như full nhưng không dựng lại log (ablation − cf)
  purelog     không dùng lịch trực: env dùng nhân sự của chính log (hôm nay), không xóa buffer, không cf (− lịch trực)
  changeonly  như full nhưng CHỈ học ở đêm trước ngày đổi cấu hình (− học hằng ngày)
  frozen      không học gì trong 30 ngày (tham chiếu: điểm xuất phát cố định)
Điểm xuất phát = mô hình thế hệ cuối của thực nghiệm 1 (common/exp1.py, D64): 8 thế hệ iteration training từ log trên
Bmid, N=200, bắt đầu từ log Random, riêng cho từng (môi trường hàng chờ, thuật toán, seed).

Baseline (tất định, cùng chuỗi ngày): heuristic cố định, Oracle (heuristic tốt nhất trên validation cho từng cấu hình —
chỉ là mốc tham chiếu), R1/R2 (luật theo lịch trực), bandit ETC/UCB trên K = min(5, T−1) heuristic bổ sung nhau chọn trên
validation của kịch bản A, "R2 + thử".
"""
import importlib
import itertools
import json
import math
import os
import shutil
import time

import numpy as np

from common import cf_replay as CF
from common import env_common as EC
from common import experiment_seeds as ES
from common import registry as R

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CFG_DIR = os.path.join(ROOT, "data", "raw", "staffing")
OUT_ROOT = "results/adapt30"
WARM_ROOT = "results/exp1"        # điểm xuất phát = mô hình thế hệ cuối của thực nghiệm 1 (results/exp1/<env>/dqn/<algo>/s<seed>)
DAYS = 30
ENVS = ("dynamic", "static", "unlimited")
SIM_MODULE = {"dynamic": "simulation.dynamic_queue_simulation", "static": "simulation.static_queue_simulation",
              "unlimited": "simulation.simulation_process"}
CAP_MULT = {"dynamic": 2, "static": 2, "unlimited": None}      # sức chứa trạm khi dựng lại log (× nhân sự)
ALGO = "MultiStepDQN"              # mặc định (pha thiết kế); lô chính thức truyền thuật toán thắng ở thực nghiệm 1
VARIANTS = ("full", "base", "purelog", "changeonly", "frozen")

CFG_A6 = ["Bmid", "B3p", "B4_gus", "base", "B5_multi", "B2_strong"]
CFG_A4 = ["Bmid", "B3p", "base", "B2_strong"]
CFG_B = ["N1_endo", "N2_endo_xray", "N3_exam", "N4_lab", "N5_mild"]
CFG_C = ["N6_endo_spiro_dexa", "N7_eye_endo_gus", "N8_endo_ecg_card", "N9_eye_spiro_card", "N10_ecg_gus_dexa"]   # D71
START_CFG = "Bmid"
# trạm bị giảm nhân sự so với base (biết từ lịch trực) — dùng cho BottleneckFirstFO và luật R1/R2
CUT = {"base": [], "Bmid": [17, 16, 15], "B3p": [17], "B4_gus": [16], "B5_multi": [14, 19, 12],
       "B2_strong": [17, 16, 15], "N1_endo": [13], "N2_endo_xray": [13, 18], "N3_exam": [5, 6, 7],
       "N4_lab": [10, 11], "N5_mild": [9],
       # D71 — thứ tự như B5_multi, B2_strong: tải giảm dần, bằng nhau thì chỉ số lớn trước
       "N6_endo_spiro_dexa": [19, 13, 15], "N7_eye_endo_gus": [13, 12, 16], "N8_endo_ecg_card": [14, 17, 13],
       "N9_eye_spiro_card": [17, 12, 15], "N10_ecg_gus_dexa": [14, 19, 16]}
HEUR = ["Greedy", "LabFirstGreedy", "ResultsFirstFixedOrder", "BottleneckFirstFO", "FixedOrder"]
UCB_C = 20.0
RHO_THRESHOLD = 1.5

N_MU, N_SD, N_LO, N_HI, SURGE_LO, SURGE_HI, N_SURGE = 200, 25, 150, 260, 280, 310, 2
# SURGE_HI 310 (không 320): B3p ở N≈320 làm người cuối xong sau 24h (pha thiết kế, chốt trước khi chạy)
WARM_GENS, WARM_EPS, NIGHT_EPS = 8, 1500, 1500
LR = 1e-4


def _dump_atomic(obj, path):
    """Ghi JSON qua file tạm rồi đổi tên (2 tiến trình song song có thể cùng ghi một file validation)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _check_v2():
    if not EC.V2:
        raise RuntimeError("adapt30 cần APIN_V2=1 (đặt trước khi import common.env_common)")


# ---------------------------------------------------------------- kịch bản
def rotation(scen, T):
    if scen == "A":
        return CFG_A4 if T == 15 else CFG_A6
    if scen == "B":
        return CFG_B
    if scen == "C":
        return CFG_C
    raise ValueError(scen)


def cfg_of(d, T, scen="A"):
    r = rotation(scen, T)
    return START_CFG if d == 0 else r[((d - 1) // T) % len(r)]


def n_schedule(seq):
    """Lịch số bệnh nhân ngày 0..30 và danh sách ngày đông của chuỗi `seq`."""
    rng = np.random.default_rng(20261207 if seq == 0 else 20270000 + seq)
    n = np.clip(np.round(rng.normal(N_MU, N_SD, DAYS + 1)), N_LO, N_HI).astype(int)
    n[0] = 200
    surge = sorted(int(x) for x in rng.choice(np.arange(1, DAYS + 1), N_SURGE, replace=False))
    for d in surge:
        n[d] = int(rng.integers(SURGE_LO, SURGE_HI + 1))
    return [int(x) for x in n], surge


def day_seed(seq, d):
    return ES.adapt30_day_seed(seq, d)


def cfg_path(name):
    return os.path.join(CFG_DIR, f"{name}.json").replace("\\", "/")


def staff_of(name):
    d = json.load(open(cfg_path(name), encoding="utf-8"))
    return [v["staff"] for v in sorted(d.values(), key=lambda x: x["id"])]


def set_config(env, name):
    """Đổi cấu hình nhân sự của 'bệnh viện' (simulator) và của env train tạo SAU lời gọi này."""
    _check_v2()
    os.environ["APIN_ACTIVITY_JSON"] = cfg_path(name)
    mod = importlib.reload(importlib.import_module(SIM_MODULE[env]))
    if list(mod.staff_arr) != staff_of(name):
        raise RuntimeError(f"simulator {env} không nhận cấu hình {name}")


def heuristic(env, name, cfg):
    if name != "BottleneckFirstFO":
        return R.make_agent(env, name)
    # thứ tự cố định: trạm bị cắt nhân sự (biết từ lịch trực) vào sớm trong cụm của nó, xét nghiệm có chờ kết quả trước
    from agents.fcfs_agent import FCFSAgent
    ag = FCFSAgent(R.get_spec(env).state_size, 21)
    labs = sorted(EC.LAB_RESULT_DELAYS, key=lambda a: -EC.LAB_RESULT_DELAYS[a])
    c1 = list(range(5, 10))
    cut = CUT[cfg]
    head = (list(range(5)) + [a for a in cut if a in c1] + [a for a in c1 if a not in cut] + labs
            + [a for a in cut if a >= 10 and a not in labs])
    ag.activity_order = head + [a for a in range(21) if a not in head]
    return ag


def simulate(env, agent, seq, d, n, qlog=None, evlog=None):
    """1 ngày bệnh viện. Trả về (LoS trung bình, giờ người cuối cùng xong)."""
    r = R.simulate_day(env, agent, day_seed(seq, d), n, queue_log_path=qlog, event_log_path=evlog)
    los = np.asarray(r["los"], dtype=float)
    if len(los) != n:
        raise RuntimeError(f"{env} ngày {d}: {len(los)}/{n} bệnh nhân xong")
    return float(los.mean()), float(np.max(np.asarray(r["arrival"], dtype=float) + los))


# ---------------------------------------------------------------- baseline
def all_configs():
    return list(dict.fromkeys(CFG_A6 + CFG_B))


def val_table(env, out_root=OUT_ROOT, cfgs=None):
    """LoS validation (5 ngày VALIDATION_SEEDS, N=200) của từng heuristic theo cấu hình — chọn Oracle / tập bandit."""
    V = {}
    for c in cfgs or all_configs():
        p = os.path.join(out_root, env, "val", f"{c}.json")
        if not os.path.exists(p):
            set_config(env, c)
            res = {h: float(R.evaluate_on_days(env, heuristic(env, h, c), ES.VALIDATION_SEEDS, 200)["mean_los"])
                   for h in HEUR}
            _dump_atomic(res, p)
        V[c] = json.load(open(p))
    return V


def heur_path(env, seq, out_root=OUT_ROOT, scen="A"):
    """Bảng tra heuristic của chuỗi `seq`: kịch bản A, B chung một file; C (thêm sau, D71) file riêng."""
    return os.path.join(out_root, env, "heur_C" if scen == "C" else "heur", f"seq{seq}.json")


def heur_matrix(env, seq, out_root=OUT_ROOT, cfgs=None, days=DAYS, scen="A"):
    """LoS từng ngày của mọi heuristic dưới mọi cấu hình trên chuỗi `seq` (bảng tra cho mọi baseline)."""
    p = heur_path(env, seq, out_root, scen)
    if scen == "C":
        cfgs = cfgs or CFG_C
    if os.path.exists(p):
        return json.load(open(p))
    ns, _ = n_schedule(seq)
    M = {"_last_finish": {}}
    for c in cfgs or all_configs():
        set_config(env, c)
        M[c], lf = {}, 0.0
        for h in HEUR:
            row = [None]
            for d in range(1, days + 1):
                los, fin = simulate(env, heuristic(env, h, c), seq, d, ns[d])
                row.append(los)
                lf = max(lf, fin)
            M[c][h] = row
        M["_last_finish"][c] = lf
    _dump_atomic(M, p)
    return M


def oracle(V):
    return {c: min(v, key=v.get) for c, v in V.items()}


def portfolio(V, k):
    """k heuristic bổ sung nhau nhất trên validation của các cấu hình kịch bản A (tập thiết kế)."""
    Va = {c: V[c] for c in CFG_A6}
    best = {c: min(v.values()) for c, v in Va.items()}
    return list(min(itertools.combinations(HEUR, k),
                    key=lambda S: sum(min(Va[c][h] for h in S) - best[c] for c in Va)))


def rho_cut(cfg):
    d = json.load(open(cfg_path(cfg), encoding="utf-8"))
    out = {}
    for v in d.values():
        i = v["id"] - 1
        if i in CUT[cfg]:
            m = v["mean_time"] if not isinstance(v["mean_time"], dict) else 2.0
            out[i] = 200 * (0.5 if i in (8, 9) else 1.0) * m / (v["staff"] * 360)
    return out


RULES = {"R1": lambda c: "BottleneckFirstFO" if CUT[c] else "Greedy",
         "R2": lambda c: "BottleneckFirstFO" if max(rho_cut(c).values(), default=0) > RHO_THRESHOLD else "Greedy"}


def strategies(M, V, T, scen):
    """LoS 30 ngày của mọi baseline trên bảng tra M (cùng chuỗi ngày)."""
    days = range(1, DAYS + 1)
    cfgs = [cfg_of(d, T, scen) for d in range(DAYS + 1)]
    orc = oracle(V)
    fixed = portfolio(V, 1)[0]
    out = {"Greedy": [M[cfgs[d]]["Greedy"][d] for d in days],
           f"{fixed} (cố định)": [M[cfgs[d]][fixed][d] for d in days],
           "Oracle": [M[cfgs[d]][orc[cfgs[d]]][d] for d in days]}
    for k, f in RULES.items():
        out[k] = [M[cfgs[d]][f(cfgs[d])][d] for d in days]
    K = max(min(len(HEUR), T - 1), 1)

    def search(first_rule=None, kind="etc"):
        res, obs, arms = [], None, None
        for d in days:
            if d == 1 or cfgs[d] != cfgs[d - 1]:
                arms = portfolio(V, K)
                if first_rule is not None:
                    f0 = first_rule(cfgs[d])
                    arms = ([f0] + [h for h in arms if h != f0])[:K]
                obs = {h: [] for h in arms}
            untried = [h for h in arms if not obs[h]]
            if untried:
                h = untried[0]
            elif kind == "etc":
                h = min(arms, key=lambda x: np.mean(obs[x]))
            else:
                n = sum(len(v) for v in obs.values())
                h = min(arms, key=lambda x: np.mean(obs[x]) - UCB_C * math.sqrt(2 * math.log(n) / len(obs[x])))
            v = M[cfgs[d]][h][d]
            obs[h].append(v)
            res.append(v)
        return res

    out["ETC bandit"] = search()
    out["UCB bandit"] = search(kind="ucb")
    out["R2 + thử"] = search(RULES["R2"])
    return out


# ---------------------------------------------------------------- RL
def _seed_all(s):
    from common import pipeline as P
    P._seed_all(s)


def new_agent(env, seed, algo=ALGO):
    ag = R.make_agent(env, algo, seed=seed)
    for pg in ag.optimizer.param_groups:
        pg["lr"] = LR
    return ag


def reset_buffer(agent, env, seed, algo=ALGO):
    fresh = R.make_agent(env, algo, seed=seed)
    agent.memory, agent.t_step = fresh.memory, 0


def train_env(env, log_path):
    e = R.make_env(env, log_path)
    e.reward_mode = "time"
    return e


def train(agent, env, e, n_eps, eps, decay, eps_min):
    """n_eps episode trong env học-từ-log `e`; trả về ε cuối."""
    max_steps = R.get_spec(env).max_steps
    for _ in range(n_eps):
        s = e.reset()
        for _ in range(max_steps):
            m = e.get_action_mask()
            a = agent.act(s, m, eps)
            ns, r, done = e.step(a)
            agent.step(s, a, r, ns, done, e.get_action_mask())
            s = ns
            if done:
                break
        eps = max(eps_min, eps * decay)
    return eps


def _quiet():
    import contextlib
    import io
    return contextlib.redirect_stdout(io.StringIO())


def warm_dir(env, seed, out_root=WARM_ROOT, algo=ALGO):
    return os.path.join(out_root, env, "dqn", algo, f"s{seed}")


def warm_path(env, seed, out_root=WARM_ROOT, algo=ALGO):
    return os.path.join(warm_dir(env, seed, out_root, algo), "final.pth")


def warmstart(env, seed, out_root=WARM_ROOT, gens=WARM_GENS, eps_per_gen=WARM_EPS, verbose=True, algo=ALGO,
              keep_gens=(1,)):
    """Giai đoạn khởi động (thực nghiệm 1): iteration training từ log trên Bmid (N=200). Thế hệ 0 = log của Random;
    thế hệ g học eps_per_gen episode từ log thế hệ g−1 rồi 'triển khai' 1 ngày để sinh log mới. Không chọn checkpoint:
    final.pth = thế hệ cuối; gen<g>.pth lưu thêm cho g trong keep_gens (thế hệ 1 = học 1 lần từ log Random)."""
    od = warm_dir(env, seed, out_root, algo)
    final = os.path.join(od, "final.pth")
    if os.path.exists(final) and os.path.exists(os.path.join(od, "history.json")):
        return final
    shutil.rmtree(od, ignore_errors=True)
    os.makedirs(od)
    set_config(env, START_CFG)
    _seed_all(1000 + seed)
    agent = new_agent(env, seed, algo)
    eps, eps_min = 0.3, 0.05
    decay = (eps_min / eps) ** (1.0 / (gens * eps_per_gen))
    t0 = time.time()
    log = os.path.join(od, "q_gen0.csv")
    hist = [{"gen": 0, "los": float(np.mean(R.simulate_day(env, None, ES.datagen_seed(seed, 0), 200,
                                                             queue_log_path=log)["los"]))}]
    for g in range(1, gens + 1):
        with _quiet():
            e = train_env(env, log)
        eps = train(agent, env, e, eps_per_gen, eps, decay, eps_min)
        if g in keep_gens and g != gens:
            agent.save(os.path.join(od, f"gen{g}.pth"))
        new = os.path.join(od, f"q_gen{g}.csv")
        los = float(np.mean(R.simulate_day(env, agent, ES.datagen_seed(seed, g), 200, queue_log_path=new)["los"]))
        for f in (log, log.replace(".csv", "_arrivals.csv")):
            if os.path.exists(f):
                os.remove(f)
        log = new
        hist.append({"gen": g, "los": los, "minutes": round((time.time() - t0) / 60, 2)})
        if verbose:
            print(f"[warm {env} {algo} s{seed}] thế hệ {g}: LoS ngày triển khai {los:.1f} | {(time.time() - t0) / 60:.1f} phút",
                  flush=True)
    agent.save(final)
    for f in os.listdir(od):
        if f.endswith(".csv"):
            os.remove(os.path.join(od, f))
    json.dump(hist, open(os.path.join(od, "history.json"), "w"), indent=1)
    return final


def make_cf_log(env, od, d_prev, old_cfg, new_cfg):
    """Queue log phản thực tế của ngày d_prev dưới nhân sự new_cfg (kèm file giờ đến)."""
    src_q, src_e = os.path.join(od, f"log_day{d_prev}.csv"), os.path.join(od, f"ev_day{d_prev}.csv")
    dst = os.path.join(od, f"cf_day{d_prev}.csv")
    CF.counterfactual_queue_log(src_e, src_q, cfg_path(old_cfg), cfg_path(new_cfg), dst, cap_mult=CAP_MULT[env])
    shutil.copyfile(src_q.replace(".csv", "_arrivals.csv"), dst.replace(".csv", "_arrivals.csv"))
    return dst


def rl_dir(env, scen, T, variant, seed, out_root=OUT_ROOT, algo=ALGO):
    return os.path.join(out_root, env, f"{scen}_T{T}", f"{variant}_{algo}_s{seed}")


def _cleanup(od, keep_day):
    for f in os.listdir(od):
        if f.endswith(".csv") and not f.startswith((f"log_day{keep_day}", f"ev_day{keep_day}")):
            os.remove(os.path.join(od, f))


def run_rl(env, scen, T, variant, seed, seq=None, out_root=OUT_ROOT, days=DAYS, night_eps=NIGHT_EPS, start=None,
           verbose=True, algo=ALGO, warm_root=WARM_ROOT):
    """30 ngày triển khai + học lại mỗi đêm, bắt đầu từ mô hình thế hệ cuối của thực nghiệm 1 (cùng thuật toán,
    cùng seed). Chuỗi ngày mặc định seq = seed."""
    assert variant in VARIANTS, variant
    seq = seed if seq is None else seq
    od = rl_dir(env, scen, T, variant, seed, out_root, algo)
    hp = os.path.join(od, "history.json")
    if os.path.exists(hp) and len(json.load(open(hp))) == days + 1:
        return json.load(open(hp))
    shutil.rmtree(od, ignore_errors=True)
    os.makedirs(od)
    ns, surge = n_schedule(seq)
    _seed_all(1000 + seed)
    agent = new_agent(env, seed, algo)
    agent.load(start or warm_path(env, seed, warm_root, algo))
    for pg in agent.optimizer.param_groups:
        pg["lr"] = LR
    t0 = time.time()
    set_config(env, cfg_of(0, T, scen))
    log, ev = os.path.join(od, "log_day0.csv"), os.path.join(od, "ev_day0.csv")
    los, fin = simulate(env, agent, seq, 0, ns[0], log, ev)
    hist = [{"day": 0, "cfg": cfg_of(0, T, scen), "N": ns[0], "los": los, "last_finish": fin}]
    meta = {"env": env, "scen": scen, "T": T, "variant": variant, "seed": seed, "seq": seq, "night_eps": night_eps,
            "surge_days": surge, "algo": algo, "lr": LR}
    for d in range(1, days + 1):
        cfg, prev = cfg_of(d, T, scen), cfg_of(d - 1, T, scen)
        changed = cfg != prev
        do_train = variant != "frozen" and (variant != "changeonly" or changed)
        cf_used = False
        if do_train:
            if changed and variant != "purelog":
                reset_buffer(agent, env, 100 * seed + d, algo)
            if changed and variant in ("full", "changeonly"):
                train_log, cf_used = make_cf_log(env, od, d - 1, prev, cfg), True
            else:
                train_log = log
            set_config(env, prev if variant == "purelog" else cfg)     # nhân sự env train
            with _quiet():
                e = train_env(env, train_log)
            train(agent, env, e, night_eps, 0.1, (0.05 / 0.1) ** (1.0 / night_eps), 0.05)
        set_config(env, cfg)                                           # bệnh viện ngày d
        log, ev = os.path.join(od, f"log_day{d}.csv"), os.path.join(od, f"ev_day{d}.csv")
        los, fin = simulate(env, agent, seq, d, ns[d], log, ev)
        _cleanup(od, d)
        hist.append({"day": d, "cfg": cfg, "N": ns[d], "changed": changed, "trained": do_train, "cf_used": cf_used,
                     "los": los, "last_finish": fin, "minutes": round((time.time() - t0) / 60, 2)})
        if verbose:
            print(f"[{env} {scen} T={T} {variant} {algo} s{seed}] ngày {d:2d} {cfg:12s} N={ns[d]:3d}"
                  f"{' (đổi)' if changed else '      '} LoS {los:6.1f} | {(time.time() - t0) / 60:.1f} phút", flush=True)
    _cleanup(od, -1)
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    json.dump(hist, open(hp, "w"), indent=1)
    return hist


# ---------------------------------------------------------------- job cho run_batch.py
def run_job(job):
    _check_v2()
    out = job.get("out", OUT_ROOT)
    t = job["task"]
    if t == "heur":
        scen = job.get("scen", "A")
        cfgs = job.get("cfgs") or (CFG_C if scen == "C" else None)
        val_table(job["env"], out, cfgs=cfgs)
        M = heur_matrix(job["env"], job["seq"], out, cfgs=cfgs, days=job.get("days", DAYS), scen=scen)
        return {"final": {"last_finish": M["_last_finish"]}}
    if t == "rl":
        algo, wroot = job["algo"], job.get("warm_root", WARM_ROOT)
        if job.get("warm_if_missing"):          # chỉ lô smoke: tự tạo điểm xuất phát nhỏ
            warmstart(job["env"], job["seed"], wroot, gens=job["warm_if_missing"][0],
                      eps_per_gen=job["warm_if_missing"][1], verbose=False, algo=algo)
        elif not os.path.exists(warm_path(job["env"], job["seed"], wroot, algo)):
            raise FileNotFoundError(f"thiếu {warm_path(job['env'], job['seed'], wroot, algo)} — cần mô hình thực nghiệm 1")
        h = run_rl(job["env"], job["scen"], job["T"], job["variant"], job["seed"], out_root=out,
                   days=job.get("days", DAYS), night_eps=job.get("eps", NIGHT_EPS), algo=algo, warm_root=wroot)
        return {"final": {"mean_los": float(np.mean([x["los"] for x in h[1:]]))}}
    raise ValueError(t)
