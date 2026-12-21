"""Lab-first Greedy (REVISION_NOTES D17).

  python -I tests/test_lab_first_greedy.py

Kiểm tra trong cả 7 simulator (tại mọi quyết định thật):
  1. Khi Blood/Urine hợp lệ -> chọn 1 trong 2 xét nghiệm (cái có chờ ước lượng ngắn hơn theo Greedy của môi trường).
  2. Khi không -> chọn giống hệt Greedy của môi trường.
  3. Luôn chọn hành động hợp lệ.
So sánh LoS và thời gian chờ trước Conclusion với Random / Fixed order / Greedy (unlimited, 2 ngày validation).
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = os.path.join(ROOT, "tests", "_out", "labfirst")
os.makedirs(OUT, exist_ok=True)

import numpy as np

from common import baseline_data as BD
from common import experiment_seeds as ES
from common import registry as R

ok_all = True


def rep(cond, msg):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg)


class Spy:
    def __init__(self, env_key):
        self.a = R.make_agent(env_key, "LabFirstGreedy")
        self.g = R.make_agent(env_key, "Greedy")
        self.n = self.lab_n = self.lab_ok = self.same = self.valid = 0

    def act(self, state, mask, eps=0.0):
        x = self.a.act(state, mask, eps)
        self.n += 1
        self.valid += int(mask[x] > 0.5)
        lab = [a for a in (10, 11) if mask[a] > 0.5]
        if lab:
            self.lab_n += 1
            m = np.zeros_like(np.asarray(mask, dtype=np.float32)); m[lab] = 1
            self.lab_ok += int(x in lab and x == self.g.act(state, m, eps))
        else:
            self.same += int(x == self.g.act(state, mask, eps))
        return x


for env_key in R.ENVS:
    sp = Spy(env_key)
    R.simulate_day(env_key, sp, ES.VALIDATION_SEEDS[0], 200)
    rep(sp.lab_ok == sp.lab_n > 0 and sp.same == sp.n - sp.lab_n and sp.valid == sp.n,
        f"{env_key}: {sp.n} quyết định — {sp.lab_n} lần chọn xét nghiệm (đúng Greedy trong 2 xét nghiệm), "
        f"còn lại giống hệt Greedy, luôn hợp lệ")

print("\nSo sánh (unlimited, 2 ngày validation, 200 BN):")
for algo in ("Random", "FixedOrder", "Greedy", "LabFirstGreedy"):
    los, waits = [], []
    for s in ES.VALIDATION_SEEDS[:2]:
        p = os.path.join(OUT, f"ev_{algo}_{s}.csv")
        d = R.simulate_day("unlimited", R.make_agent("unlimited", algo), s, 200, event_log_path=p)
        los.append(d["avg_time"])
        for c in BD.parse_event_log(p):
            k = c.acts.index(20)
            waits.append(c.step_durations[k] - c.service_durations[k])
    print(f"  {algo:15s} LoS {np.mean(los):6.1f} | chờ kết quả XN trước Conclusion TB {np.mean(waits):5.1f} phút")
print("KET QUA CHUNG:", "PASS" if ok_all else "FAIL")
