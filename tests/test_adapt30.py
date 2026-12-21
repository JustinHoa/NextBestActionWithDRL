"""D63: kịch bản 30 ngày đổi nhân sự (common/adapt30.py, common/cf_replay.py, lô adapt30_* trong common/batches.py).

  python -I tests/test_adapt30.py          # ~10 phút

Kiểm tra: lịch số bệnh nhân + seed ngày (chuỗi dev khớp pha thiết kế, chuỗi test tách rời); xoay vòng cấu hình;
đổi cấu hình áp vào cả simulator lẫn env train ở 3 môi trường; BottleneckFirstFO; hồi quy với bảng tra pha thiết kế;
dựng lại log tái tạo đúng log thật khi không đổi nhân sự (3 môi trường); baseline; 5 biến thể RL làm đúng điều đã mô tả
(học đêm nào, dùng log nào, nhân sự nào); chạy lại thì bỏ qua; lô Kaggle.
"""
import json
import os
import shutil
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ["APIN_V2"] = "1"
os.chdir(REPO)
sys.path.insert(0, REPO)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import adapt30 as A  # noqa: E402
from common import cf_replay as CF  # noqa: E402
from common import experiment_seeds as ES  # noqa: E402
from common import registry as R  # noqa: E402
from common import batches as B  # noqa: E402
from common.batches import adapt30_rl_plan, get_batch  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_out", "adapt30")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
ok = True


def chk(n, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {n} {info}", flush=True)


# ---------------------------------------------------------------- lịch + seed
DEV_N = [200, 215, 173, 206, 310, 197, 188, 201, 177, 193, 171, 220, 203, 216, 174, 219, 175, 206, 197, 195, 184, 211,
         223, 171, 216, 186, 172, 233, 288, 214, 150]
ns0, sg0 = A.n_schedule(0)
chk("chuỗi dev = lịch pha thiết kế", ns0 == DEV_N and sg0 == [4, 28])
chk("seed ngày chuỗi dev = pha thiết kế", all(A.day_seed(0, d) == ES.datagen_seed(50, d) for d in range(31)))
scheds = [A.n_schedule(q) for q in range(1, 6)]
good = all(len(sg) == 2 and all(A.SURGE_LO <= ns[d] <= A.SURGE_HI for d in sg)
           and all(A.N_LO <= ns[d] <= A.N_HI for d in range(1, 31) if d not in sg) and ns[0] == 200 for ns, sg in scheds)
chk("chuỗi test 1–5: N trong khoảng, đúng 2 ngày đông", good)
chk("chuỗi test khác nhau và khác dev", len({tuple(ns) for ns, _ in scheds} | {tuple(ns0)}) == 6)
test_seeds = {A.day_seed(q, d) for q in range(1, 6) for d in range(31)}
other = set(ES.TEST_SEEDS) | set(ES.VALIDATION_SEEDS) | {ES.datagen_seed(s, g) for s in range(1, 6) for g in range(9)}
chk("seed ngày test tách rời validation/test cũ/warm start", not (test_seeds & other) and len(test_seeds) == 155)

# ---------------------------------------------------------------- xoay vòng cấu hình
chk("A T=6", [A.cfg_of(d, 6) for d in (0, 1, 7, 13, 19, 25, 30)] ==
    ["Bmid", "Bmid", "B3p", "B4_gus", "base", "B5_multi", "B5_multi"])
chk("A T=3", [A.cfg_of(d, 3) for d in (1, 4, 16, 19, 28)] == ["Bmid", "B3p", "B2_strong", "Bmid", "base"])
chk("A T=15", [A.cfg_of(d, 15) for d in (1, 15, 16, 30)] == ["Bmid", "Bmid", "B3p", "B3p"])
chk("B T=6", [A.cfg_of(d, 6, "B") for d in (0, 1, 7, 13, 19, 25, 30)] ==
    ["Bmid", "N1_endo", "N2_endo_xray", "N3_exam", "N4_lab", "N5_mild", "N5_mild"])

# ---------------------------------------------------------------- cấu hình áp vào simulator + env train
q0 = os.path.join(OUT, "q0.csv")
R.simulate_day("dynamic", None, 1, 30, queue_log_path=q0)
bad = []
for env in A.ENVS:
    for c in ("Bmid", "B3p", "N3_exam", "N4_lab"):
        A.set_config(env, c)
        with A._quiet():
            e = R.make_env(env, q0)
        if list(e.staff_arr) != A.staff_of(c):
            bad.append((env, c))
chk("đổi cấu hình: simulator + env train cùng nhân sự (3 môi trường × 4 cấu hình)", not bad, str(bad))
diff = {c: {i for i, (x, y) in enumerate(zip(A.staff_of(c), A.staff_of("base"))) if x != y} for c in A.CUT}
chk("CUT = đúng các trạm bị giảm nhân sự trong file cấu hình", all(diff[c] == set(A.CUT[c]) for c in A.CUT),
    str({c: sorted(diff[c]) for c in A.CUT if diff[c] != set(A.CUT[c])}))
chk("cấu hình B chỉ cắt trạm chưa cắt ở A", not (set().union(*[set(A.CUT[c]) for c in A.CFG_B])
                                                & set().union(*[set(A.CUT[c]) for c in A.CFG_A6])))

# ---------------------------------------------------------------- BottleneckFirstFO
same = True
for c in A.CFG_A6:
    old = list(range(10)) + [10, 11, 18] + [b for b in A.CUT[c] if b not in (10, 11, 18)]
    old = old + [a for a in range(21) if a not in old]
    same &= A.heuristic("dynamic", "BottleneckFirstFO", c).activity_order == old
chk("BottleneckFirstFO ở cấu hình A = định nghĩa pha thiết kế", same)
o = A.heuristic("dynamic", "BottleneckFirstFO", "N3_exam").activity_order
chk("BottleneckFirstFO N3_exam: trạm cắt ở cụm 1 vào đầu cụm", o[:8] == [0, 1, 2, 3, 4, 5, 6, 7] and o[8:10] == [8, 9])

# ---------------------------------------------------------------- hồi quy với pha thiết kế (bảng tra dev)
ref = {("Bmid", "Greedy", 1): 311.005769446447, ("B3p", "BottleneckFirstFO", 4): 619.8155352555857,
       ("B5_multi", "BottleneckFirstFO", 2): 356.37626313136457}
dev = []
for (c, h, d), v in ref.items():
    A.set_config("dynamic", c)
    dev.append(abs(A.simulate("dynamic", A.heuristic("dynamic", h, c), 0, d, ns0[d])[0] - v))
chk("LoS heuristic chuỗi dev == bảng tra pha thiết kế (3 ô)", max(dev) < 1e-9, str(dev))

# ---------------------------------------------------------------- dựng lại log: hiệu chuẩn (không đổi nhân sự)
for env in A.ENVS:
    A.set_config(env, "B3p")
    q, ev = os.path.join(OUT, f"cal_{env}.csv"), os.path.join(OUT, f"cal_{env}_ev.csv")
    A.simulate(env, R.make_agent(env, "Greedy"), 0, 1, 200, q, ev)
    out = CF.counterfactual_queue_log(ev, q, A.cfg_path("B3p"), A.cfg_path("B3p"), os.path.join(OUT, "_t.csv"),
                                      cap_mult=None)
    real = pd.read_csv(q)
    err = np.abs(out.drop(columns="Time").values - real.drop(columns="Time").values)
    chk(f"dựng lại log {env}: tái tạo log thật khi giữ nhân sự", err[1:].max() == 0 and err.max() <= 1,
        f"(sai số lớn nhất {err.max():.0f} người, ngoài phút 0: {err[1:].max():.0f})")
A.set_config("dynamic", "Bmid")
q, ev = os.path.join(OUT, "cal_dynamic.csv"), os.path.join(OUT, "cal_dynamic_ev.csv")
A.simulate("dynamic", R.make_agent("dynamic", "Greedy"), 0, 1, 200, q, ev)
cf = CF.counterfactual_queue_log(ev, q, A.cfg_path("Bmid"), A.cfg_path("B3p"), os.path.join(OUT, "_t2.csv"), cap_mult=2)
chk("dựng lại log Bmid->B3p: SA tim không quá 2×5 người, tổng lượt khám giữ nguyên",
    cf["Cardiac Ultrasound"].max() <= 10 and pd.read_csv(q)["Cardiac Ultrasound"].max() > 10)

# ---------------------------------------------------------------- baseline trên bảng tra giả
V = {c: {h: 100.0 + i for i, h in enumerate(A.HEUR)} for c in A.all_configs()}
for c in A.all_configs():
    if A.RULES["R2"](c) == "BottleneckFirstFO":
        V[c]["BottleneckFirstFO"] = 90.0
M = {c: {h: [None] + [V[c][h] + d * 0.01 for d in range(1, 31)] for h in A.HEUR} for c in A.all_configs()}
r2 = {c: A.RULES["R2"](c) for c in A.all_configs()}
chk("R2: BFFO đúng ở cấu hình ρ>1.5", r2 == {"Bmid": "Greedy", "B3p": "BottleneckFirstFO", "B4_gus": "BottleneckFirstFO",
                                             "base": "Greedy", "B5_multi": "BottleneckFirstFO",
                                             "B2_strong": "BottleneckFirstFO", "N1_endo": "BottleneckFirstFO",
                                             "N2_endo_xray": "BottleneckFirstFO", "N3_exam": "Greedy",
                                             "N4_lab": "Greedy", "N5_mild": "Greedy"}, str(r2))
for scen, T in (("A", 3), ("A", 6), ("A", 15), ("B", 6)):
    S = A.strategies(M, V, T, scen)
    chk(f"baseline {scen} T={T}: đủ 30 ngày, Oracle = R2 trên bảng giả, Oracle ≤ mọi baseline",
        all(len(v) == 30 for v in S.values()) and S["Oracle"] == S["R2"]
        and all(np.mean(S["Oracle"]) <= np.mean(v) + 1e-9 for v in S.values()))
chk("bandit: tập heuristic chỉ chọn trên kịch bản A", A.portfolio(V, 2) == A.portfolio({c: V[c] for c in A.CFG_A6}, 2))

# ---------------------------------------------------------------- RL: điểm xuất phát + 5 biến thể (bản nhỏ)
seen = []
_orig_train_env = A.train_env


def spy_train_env(env, log_path):
    e = _orig_train_env(env, log_path)
    seen.append((os.path.basename(log_path), int(e.staff_arr[17])))
    return e


A.train_env = spy_train_env
wp = A.warmstart("dynamic", 1, OUT, gens=1, eps_per_gen=20, verbose=False)
chk("điểm xuất phát: có final.pth, xóa log", os.path.exists(wp) and not any(f.endswith(".csv")
                                                                            for f in os.listdir(os.path.dirname(wp))))
H = {}
for v in A.VARIANTS:
    seen.clear()
    H[v] = (A.run_rl("dynamic", "A", 1, v, 1, seq=0, out_root=OUT, days=3, night_eps=20, verbose=False, warm_root=OUT),
            list(seen))
# T=1: ngày 1 Bmid (không đổi), ngày 2 B3p (đổi), ngày 3 B4_gus (đổi). SA tim: Bmid 8, B3p 5, B4_gus 12
h, s = H["full"]
chk("full: học mỗi đêm; đêm đổi học trên log dựng lại, nhân sự ngày mai",
    [x["trained"] for x in h[1:]] == [True] * 3 and [x["cf_used"] for x in h[1:]] == [False, True, True]
    and s == [("log_day0.csv", 8), ("cf_day1.csv", 5), ("cf_day2.csv", 12)], str(s))
h, s = H["base"]
chk("base: như full nhưng log thật", [x["cf_used"] for x in h[1:]] == [False] * 3
    and s == [("log_day0.csv", 8), ("log_day1.csv", 5), ("log_day2.csv", 12)], str(s))
h, s = H["purelog"]
chk("purelog: log thật + nhân sự của chính log (không biết lịch trực)", [x["cf_used"] for x in h[1:]] == [False] * 3
    and s == [("log_day0.csv", 8), ("log_day1.csv", 8), ("log_day2.csv", 5)], str(s))
h, s = H["changeonly"]
chk("changeonly: chỉ học đêm đổi cấu hình (log dựng lại)", [x["trained"] for x in h[1:]] == [False, True, True]
    and s == [("cf_day1.csv", 5), ("cf_day2.csv", 12)], str(s))
h, s = H["frozen"]
chk("frozen: không học", [x["trained"] for x in h[1:]] == [False] * 3 and s == [])
fz = R.make_agent("dynamic", A.ALGO, seed=1)
fz.load(wp)
w0 = {k: v.clone() for k, v in fz.qnetwork_local.state_dict().items()}
chk("frozen: LoS = điểm xuất phát (cùng chuỗi ngày)",
    abs(H["frozen"][0][1]["los"] - (A.set_config("dynamic", "Bmid") or A.simulate("dynamic", fz, 0, 1, ns0[1])[0])) < 1e-9)
chk("frozen: không đổi trọng số", all(torch.equal(w0[k], v) for k, v in fz.qnetwork_local.state_dict().items()))
chk("thư mục RL chỉ còn history/meta (đã xóa log)",
    sorted(os.listdir(A.rl_dir("dynamic", "A", 1, "full", 1, OUT))) == ["history.json", "meta.json"])
again = A.run_rl("dynamic", "A", 1, "full", 1, seq=0, out_root=OUT, days=3, night_eps=20, verbose=False, warm_root=OUT)
chk("chạy lại: bỏ qua, trả kết quả cũ", again == H["full"][0])
for env in ("static", "unlimited"):
    seen.clear()
    A.warmstart(env, 1, OUT, gens=1, eps_per_gen=10, verbose=False)
    h = A.run_rl(env, "A", 1, "full", 1, seq=0, out_root=OUT, days=2, night_eps=10, verbose=False, warm_root=OUT)
    chk(f"{env}: full chạy hết, đêm đổi dùng log dựng lại", h[2]["cf_used"] and seen[-1] == ("cf_day1.csv", 5), str(seen))
A.train_env = _orig_train_env

# ---------------------------------------------------------------- thuật toán khác + lô Kaggle
seen.clear()
A.train_env = spy_train_env
A.warmstart("dynamic", 1, OUT, gens=1, eps_per_gen=10, verbose=False, algo="Rainbow")
h = A.run_rl("dynamic", "A", 1, "full", 1, seq=0, out_root=OUT, days=2, night_eps=10, verbose=False, warm_root=OUT,
             algo="Rainbow")
A.train_env = _orig_train_env
md = A.rl_dir("dynamic", "A", 1, "full", 1, OUT, "Rainbow")
chk("thuật toán khác (Rainbow): điểm xuất phát + 30 ngày riêng thư mục, meta ghi đúng thuật toán",
    json.load(open(os.path.join(md, "meta.json")))["algo"] == "Rainbow" and md != A.rl_dir("dynamic", "A", 1, "full", 1, OUT))
plan = adapt30_rl_plan("X", ["Y", "Z"])
chk("kế hoạch thực nghiệm 2–4: 62 lần + 6 lần kiểm tra thuật toán", len(plan) == 68 == len(set(plan))
    and sum(p[5] != "X" for p in plan) == 6)
e1 = get_batch("exp1")
heur_seq = {(j["env"], j["seq"]) for j in e1 if j["kind"] == "adapt30"}
chk("đợt 1 có bảng tra 30 ngày cho đúng (môi trường, chuỗi) của thực nghiệm 2",
    {(p[0], p[4]) for p in adapt30_rl_plan("X")} == heur_seq)
chk("đợt 1 có điểm xuất phát (thực nghiệm 1) cho mọi (môi trường, seed) của thực nghiệm 2, mọi thuật toán",
    all({(p[0], p[4]) for p in adapt30_rl_plan("X")} <= {(j["env"], j["seed"]) for j in e1 if j.get("task") == "dqn"
                                                        and j["algo"] == a} for a in R.LEARNING_ALGOS))
try:
    get_batch("exp2")
    blocked = B.EXP2_ALGO is not None
except RuntimeError:
    blocked = True
chk("đợt 2 không chạy được khi chưa chọn thuật toán", blocked)

print("KET QUA CHUNG:", "PASS" if ok else "FAIL")
