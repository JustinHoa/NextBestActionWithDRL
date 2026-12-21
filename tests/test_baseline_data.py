"""G1–G5 (BASELINE_AUDIT): seed tách rời, log baseline, thời lượng bước, ngữ cảnh cho agent.

  python -I tests/test_baseline_data.py

Kiểm tra:
  1. Các nhóm seed (test / validation / log baseline / sinh dữ liệu) không giao nhau; dùng seed test để sinh log -> lỗi.
  2. Sinh log; gọi lại khi không đổi gì -> dùng lại (không ghi lại file); manifest lệch -> sinh lại.
  3. parse: nhóm bệnh nhân suy ra từ trace == kịch bản thật (giới tính/hôn nhân); số hoạt động đúng (19/20/21).
  4. G3: tổng thời lượng bước == LoS từng bệnh nhân (== simulator); bước >= (COMPLETE-START);
     có ca chờ kết quả xét nghiệm nằm trong bước Conclusion.
  5. G5: agent có observe_context nhận đúng lịch sử theo thứ tự + thời gian đã trôi qua tại mọi quyết định;
     lịch sử == tập hoạt động đã xong trong state.
"""
import json
import os
import random
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = os.path.join(ROOT, "tests", "_out", "baseline_data")
shutil.rmtree(OUT, ignore_errors=True)

import numpy as np

from agents.greedy_agent import GreedyAgent
from common import baseline_data as BD
from common import experiment_seeds as ES
from common import registry as R
from simulation.scenario_common import generate_patient_scenarios

ok_all = True


def rep(cond, msg):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg)


N = 80
SEEDS = ES.BASELINE_LOG_SEEDS[:3]

# 1
groups = [set(ES.TEST_SEEDS), set(ES.VALIDATION_SEEDS), set(ES.BASELINE_LOG_SEEDS),
          {ES.datagen_seed(s, g) for s in ES.TRAIN_SEEDS for g in range(10)}]
rep(all(not (a & b) for i, a in enumerate(groups) for b in groups[i + 1:]), "1. 4 nhóm seed không giao nhau")
rep(len(ES.TEST_SEEDS) == 20 and len(ES.VALIDATION_SEEDS) == 5 and len(ES.BASELINE_LOG_SEEDS) == 20 and
    ES.TEST_SEEDS[:10] == list(range(900_001, 900_011)) and ES.VALIDATION_SEEDS[:3] == list(range(800_001, 800_004)),
    "1. 20 ngày test, 5 ngày validation (D48; 10 / 3 ngày đầu giữ seed cũ), 20 ngày log baseline")
try:
    BD.generate_baseline_logs(OUT, [ES.TEST_SEEDS[0]], N, verbose=False)
    rep(False, "1. dùng seed test để sinh log baseline phải báo lỗi")
except ValueError:
    rep(True, "1. dùng seed test để sinh log baseline -> báo lỗi (chặn rò rỉ)")

# 2
paths = BD.generate_baseline_logs(OUT, SEEDS, N, verbose=False)
mt = [os.path.getmtime(p) for p in paths]
paths2 = BD.generate_baseline_logs(OUT, SEEDS, N, verbose=False)
rep(paths2 == paths and [os.path.getmtime(p) for p in paths] == mt, "2. gọi lại khi không đổi gì -> dùng lại log")
man = os.path.join(OUT, "manifest.json")
d = json.load(open(man)); d["sim_hash"] = "stale"; json.dump(d, open(man, "w"))
os.utime(paths[0], (0, 0))
BD.generate_baseline_logs(OUT, SEEDS, N, verbose=False)
rep(os.path.getmtime(paths[0]) > 0 and json.load(open(man))["sim_hash"] != "stale",
    "2. hash code simulator lệch -> sinh lại log (không dùng cache cũ)")

# 3, 4
cases = BD.load_baseline_cases(OUT, SEEDS, N, verbose=False)
rep(len(cases) == N * len(SEEDS), f"3. đủ {N * len(SEEDS)} ca")
prof_ok = n_ok = sum_ok = step_ok = sim_ok = True
lab_seen = 0
for s in SEEDS:
    scen = generate_patient_scenarios(N, random.Random(s))
    det = R.simulate_day("unlimited", None, s, N)
    day = {c.case_id: c for c in cases if c.day_seed == s}
    for pid, sc in enumerate(scen):
        c = day[f"{s}:{pid}"]
        exp = (BD.PROFILE_MALE if sc["gender"] == "Male" else
               BD.PROFILE_FEMALE_MARRIED if sc["marital"] == "Married" else BD.PROFILE_FEMALE_SINGLE)
        prof_ok &= c.profile == exp
        n_ok &= len(c.acts) == {0: 19, 1: 20, 2: 21}[exp] and len(set(c.acts)) == len(c.acts)
        sum_ok &= abs(sum(c.step_durations) - c.los) < 1e-6
        sim_ok &= abs(c.los - det["los"][pid]) < 1e-6
        step_ok &= all(st >= sv - 1e-9 for st, sv in zip(c.step_durations, c.service_durations))
        k = c.acts.index(20)
        if c.step_durations[k] - c.service_durations[k] > 1.0:
            lab_seen += 1
rep(prof_ok, "3. nhóm bệnh nhân suy ra từ trace == giới tính/hôn nhân trong kịch bản")
rep(n_ok, "3. số hoạt động đúng theo nhóm (nam 19, nữ độc thân 20, nữ có gia đình 21), không lặp")
rep(sum_ok, "4. G3: tổng thời lượng bước == LoS từng bệnh nhân")
rep(sim_ok, "4. LoS từ log == LoS simulator trả về")
rep(step_ok, "4. thời lượng bước >= COMPLETE-START của hoạt động đó")
rep(lab_seen > 0, f"4. G3: thời gian chờ kết quả xét nghiệm nằm trong bước Conclusion ({lab_seen} ca chờ > 1 phút)")


# 5
class Probe(GreedyAgent):
    def __init__(self):
        super().__init__(47, 21)
        self.log = []
        self._ctx = None

    def observe_context(self, history, elapsed, now):
        self._ctx = (list(history), elapsed, now)

    def act(self, state, mask, eps=0.0):
        self.log.append((self._ctx, np.array(state[2:23])))
        self._ctx = None
        return super().act(state, mask, eps)


probe = Probe()
p = os.path.join(OUT, "probe_events.csv")
R.simulate_day("unlimited", probe, SEEDS[0], N, event_log_path=p)
pc = {round(c.arrival, 9): c for c in BD.parse_event_log(p)}
ctx_ok = all(ctx is not None for ctx, _ in probe.log)
match_ok = True
for (hist, elapsed, now), done in probe.log:
    c = pc.get(round(now - elapsed, 9))
    match_ok &= c is not None and c.acts[:len(hist)] == hist and set(hist) == set(np.where(done > 0.5)[0])
rep(ctx_ok and len(probe.log) > 0, f"5. G5: agent nhận ngữ cảnh ở mọi quyết định ({len(probe.log)} lần)")
rep(match_ok, "5. G5: lịch sử theo đúng thứ tự trong event log, thời gian đã trôi qua đúng, khớp state")

print("KET QUA CHUNG:", "PASS" if ok_all else "FAIL")
