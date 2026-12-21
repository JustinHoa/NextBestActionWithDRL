"""D64: thực nghiệm 1 (common/exp1.py) + đường chạy phương pháp đã công bố ở mọi môi trường.

  python -I tests/test_exp1.py          # ~10 phút

Kiểm tra: tập heuristic; huấn luyện DQN lưu thế hệ 1 + thế hệ cuối và đánh giá đúng 2 mô hình đó trên đúng ngày
validation/test (đánh giá lại độc lập ra cùng số); heuristic tất định; phương pháp đã công bố học từ log Random sinh bởi
CHÍNH môi trường + cấu hình Bmid (không phải unlimited như lô cũ), log riêng từng job rồi xóa; manifest log đổi khi đổi
cấu hình/môi trường; quy tắc chọn thuật toán; chạy lại thì bỏ qua.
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
import torch  # noqa: E402

from common import adapt30 as A  # noqa: E402
from common import exp1 as E  # noqa: E402
from common import registry as R  # noqa: E402

OUT = os.path.join("tests", "_out", "exp1")
shutil.rmtree(OUT, ignore_errors=True)
ok = True
VS, TS = [800_001], [900_001, 900_002]


def chk(n, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {n} {info}", flush=True)


chk("6 DQN, 6 heuristic, 5 phương pháp đã công bố (1 / paper) có trong code",
    len(E.DQNS) == 6 and E.HEURS == ["Greedy", "LabFirstGreedy", "FixedOrder", "ResultsFirstFixedOrder",
                                      "BottleneckFirstFO", "Random"] and len(E.RELATED) == 5)

# ---------------------------------------------------------------- DQN: thế hệ 1 + thế hệ cuối
r = E.run_dqn("dynamic", "MultiStepDQN", 1, OUT, gens=2, eps=20, val_seeds=VS, test_seeds=TS, verbose=False)
d = A.warm_dir("dynamic", 1, OUT, "MultiStepDQN")
chk("DQN: lưu gen1.pth + final.pth + eval.json, đã xóa log",
    all(os.path.exists(os.path.join(d, f)) for f in ("gen1.pth", "final.pth", "eval.json", "history.json"))
    and not any(f.endswith(".csv") for f in os.listdir(d)))
chk("DQN: lịch sử 3 thế hệ (0 = Random, 1, 2)", [h["gen"] for h in r["history"]] == [0, 1, 2])
g1, fn = (torch.load(os.path.join(d, f), map_location="cpu") for f in ("gen1.pth", "final.pth"))
k = next(iter(g1)) if isinstance(g1, dict) else None
chk("DQN: thế hệ 1 khác thế hệ cuối (đã học thêm)", k is None or not all(torch.equal(g1[x], fn[x]) for x in g1
                                                                       if torch.is_tensor(g1[x])))
A.set_config("dynamic", "Bmid")
for tag, f in (("gen1", "gen1.pth"), ("final", "final.pth")):
    ag = R.make_agent("dynamic", "MultiStepDQN", seed=1)
    ag.load(os.path.join(d, f))
    v = R.evaluate_on_days("dynamic", ag, VS, 200)["mean_los"]
    t = R.evaluate_on_days("dynamic", ag, TS, 200)["day_means"]
    chk(f"DQN {tag}: đánh giá lại độc lập ra đúng số (val, test từng ngày)",
        abs(v - r[tag]["val"]) < 1e-9 and np.allclose(t, r[tag]["test_days"]), f"val {v:.2f}")
chk("DQN: đúng số ngày val/test", len(r["final"]["val_days"]) == 1 and len(r["final"]["test_days"]) == 2)
r2 = E.run_dqn("dynamic", "MultiStepDQN", 1, OUT, gens=2, eps=20, val_seeds=VS, test_seeds=TS, verbose=False)
chk("DQN: chạy lại thì bỏ qua", r2 == r)
r3 = E.run_dqn("static", "Rainbow", 1, OUT, gens=2, eps=10, val_seeds=VS, test_seeds=TS, verbose=False)
chk("DQN Rainbow ở static chạy được", np.isfinite(r3["final"]["test"]) and r3["algo"] == "Rainbow")

# ---------------------------------------------------------------- heuristic
H = E.run_heuristics("dynamic", OUT, val_seeds=VS, test_seeds=TS)
chk("heuristic: đủ 6, có val + test", set(H) == set(E.HEURS) and all(len(h["test_days"]) == 2 for h in H.values()))
A.set_config("dynamic", "Bmid")
again = R.evaluate_on_days("dynamic", A.heuristic("dynamic", "Greedy", "Bmid"), TS, 200)["mean_los"]
chk("heuristic tất định: Greedy chạy lại ra cùng số", abs(again - H["Greedy"]["test"]) < 1e-9)
rnd = R.evaluate_on_days("dynamic", None, TS, 200)["mean_los"]
chk("Random = chính sách ngẫu nhiên của simulator", abs(rnd - H["Random"]["test"]) < 1e-9)

# ---------------------------------------------------------------- phương pháp đã công bố: log đúng môi trường
calls = []
_orig = R.simulate_day


def spy(env_key, agent, seed, num_patients=200, **kw):
    if kw.get("event_log_path") and agent is None:
        import simulation.dynamic_queue_simulation as DS
        calls.append((env_key, seed, int(DS.staff_arr[17]) if env_key == "dynamic" else None))
    return _orig(env_key, agent, seed, num_patients, **kw)


R.simulate_day = spy
for env in ("dynamic", "static"):
    calls.clear()
    p = E.run_related(env, "FORLAPS", 1, OUT, val_seeds=VS, test_seeds=TS, log_seeds=[700_001, 700_002],
                      quick={"n_copies": 3}, verbose=False)
    chk(f"related FORLAPS {env}: log Random sinh bởi chính môi trường {env}",
        [c[0] for c in calls] == [env, env] and [c[1] for c in calls] == [700_001, 700_002], str(calls))
    chk(f"related FORLAPS {env}: có kết quả val + test, đã xóa log riêng",
        np.isfinite(p["final"]["test_los"]) and not os.path.exists(os.path.join(OUT, "_logs", f"{env}_FORLAPS_s1")))
calls.clear()
E.run_related("dynamic", "NextBestAction", 1, OUT, val_seeds=VS, test_seeds=TS, log_seeds=[700_001, 700_002],
              quick={"max_epochs": 2}, verbose=False)
chk("related NextBestAction dynamic: log dynamic, nhân sự Bmid", calls and all(c[0] == "dynamic" and c[2] == 8
                                                                              for c in calls), str(calls))
for algo, q in (("LearningToAct", {}), ("HundoganQL", {"episodes": 1000, "n_candidates": 1}),
                ("SolimanDQN", {"episodes": 60, "n_candidates": 1})):
    calls.clear()
    p = E.run_related("static", algo, 1, OUT, val_seeds=VS, test_seeds=TS, log_seeds=[700_001, 700_002], quick=q,
                      verbose=False)
    chk(f"related {algo} static: học từ log static, có kết quả", [c[0] for c in calls] == ["static", "static"]
        and np.isfinite(p["final"]["test_los"]))
R.simulate_day = _orig
chk("related: thư mục kết quả đúng chỗ", os.path.exists(os.path.join(E.related_dir("dynamic", "FORLAPS", 1, OUT),
                                                                    "progress.json")))

# manifest log: đổi môi trường / cấu hình -> sinh lại
from common import baseline_data as BD  # noqa: E402
ld = os.path.join(OUT, "_manifest")
A.set_config("dynamic", "Bmid")
BD.generate_baseline_logs(ld, [700_001], 30, verbose=False, env="dynamic")
m1 = json.load(open(os.path.join(ld, "manifest.json")))
A.set_config("dynamic", "B3p")
BD.generate_baseline_logs(ld, [700_001], 30, verbose=False, env="dynamic")
m2 = json.load(open(os.path.join(ld, "manifest.json")))
BD.generate_baseline_logs(ld, [700_001], 30, verbose=False, env="static")
m3 = json.load(open(os.path.join(ld, "manifest.json")))
chk("manifest log baseline ghi môi trường + cấu hình (đổi thì sinh lại)",
    m1["config_hash"] != m2["config_hash"] and m3["env"] == "static" and m1["env"] == "dynamic")

# ---------------------------------------------------------------- quy tắc chọn thuật toán
sel = os.path.join(OUT, "_sel")
fake = {"DQN": 310, "DDQN": 305, "Dueling": 300, "PerDQN": 299, "MultiStepDQN": 301, "Rainbow": 320}
for a, base in fake.items():
    for s in (1, 2, 3):
        A._dump_atomic({"final": {"val": base + s - 2}}, os.path.join(A.warm_dir("dynamic", s, sel, a), "eval.json"))
rank, missing = E.select_algo(sel, seeds=[1, 2, 3])
chk("chọn thuật toán: xếp theo LoS validation TB các seed", [a for a, _ in rank][:3] == ["PerDQN", "Dueling",
                                                                                         "MultiStepDQN"]
    and not missing)
_, missing = E.select_algo(sel, seeds=[1, 2, 3, 4])
chk("chọn thuật toán: báo seed còn thiếu", len(missing) == 6)

print("KET QUA CHUNG:", "PASS" if ok else "FAIL")
