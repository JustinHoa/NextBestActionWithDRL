"""NBA (Weinzierl et al. 2020) cài lại theo paper (BASELINE_AUDIT §B, §D) — sửa N1, N2.

  python -I tests/test_nba.py

Kiểm tra:
  1. Kiến trúc Tax et al.: LSTM chung + 2 nhánh LSTM; Nadam; dừng sớm (số epoch < tối đa khi đã hội tụ).
  2. N1: tiền tố đưa vào LSTM = lịch sử THEO THỨ TỰ THẬT (từ ngữ cảnh), không sắp xếp lại.
  3. N2: KPI tổng = thời gian đã trôi qua thật + KPI hậu tố dự đoán; vượt ngưỡng t (= LoS TB log) mới can thiệp.
  4. kNN trên (hoạt động, KPI): đúng k láng giềng gần nhất (so với tìm vét cạn); KPI thay đổi -> láng giềng thay đổi.
  5. BPS: hậu tố ứng viên chỉ được chấp nhận khi thực hiện được và hoàn thành đúng phần còn lại;
     ứng viên được xét theo tổng KPI tăng dần.
  6. Chạy thật: chọn k ∈ {5,10,15} trên 2 ngày validation, 0 hành động không hợp lệ, in tỉ lệ can thiệp.
"""
import os
import random
import shutil
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = os.path.join(ROOT, "tests", "_out", "nba")
shutil.rmtree(OUT, ignore_errors=True)

import numpy as np
import torch

from agents import next_best_action_agent as N
from common import baseline_data as BD
from common import experiment_seeds as ES
from common import registry as R

ok_all = True


def rep(cond, msg):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg)


cases = BD.load_baseline_cases(os.path.join(OUT, "logs"), ES.BASELINE_LOG_SEEDS[:5], 200, verbose=False)
t0 = time.time()
ag = N.NextBestActionAgent(seed=0, max_epochs=60)
info = ag.train(cases, verbose=False)
t_train = time.time() - t0

# 1
m = ag.mpp
rep(isinstance(m.shared, torch.nn.LSTM) and isinstance(m.act_lstm, torch.nn.LSTM) and isinstance(m.kpi_lstm, torch.nn.LSTM),
    "1. LSTM chung + 2 nhánh LSTM (hoạt động / KPI)")
rep(info["epochs"] < 60, f"1. dừng sớm sau {info['epochs']} epoch (val loss {info['best_val_loss']:.3f}, "
                         f"độ chính xác hoạt động kế tiếp {info['next_activity_acc_val']:.3f}); huấn luyện {t_train:.0f}s")
rep(abs(ag.threshold - np.mean([c.los for c in cases])) < 1e-9, f"3. ngưỡng t = LoS TB của log ({ag.threshold:.1f})")

# 2, 3
c = next(c for c in cases if c.acts[5:8] != sorted(c.acts[5:8]))
hist = c.acts[:8]
seen = []
orig = ag._predict_next
ag._predict_next = lambda p: (seen.append(list(p)), orig(p))[1]
st = np.zeros(47); st[0] = 1 if c.profile == 0 else 0; st[1] = 1 if c.profile == 2 else 0
done = sum(1 << a for a in hist)
for a in hist:
    st[2 + a] = 1
mask = BD.rule_mask(c.profile, done)
ag.observe_context(hist, 0.0, 0.0)
ag.act(st, mask)
rep(seen and seen[0] == hist and hist != sorted(hist), f"2. N1: tiền tố = thứ tự thật {hist} (không sắp xếp)")
ag._predict_next = orig
ag.stats = {k: 0 for k in ag.stats}
ag.observe_context(hist, 0.0, 0.0); ag.act(st, mask)
low = ag.stats["prescriptive"]
ag.observe_context(hist, 10 * ag.threshold, 0.0); ag.act(st, mask)
high = ag.stats["prescriptive"] - low
_, sk = ag._predict_suffix(hist)
rep(low == int(sum(sk) > ag.threshold) and high == 1,
    f"3. N2: elapsed=0 -> can thiệp={low} (KPI hậu tố {sum(sk):.0f} so với t); elapsed=10t -> can thiệp")

# 4
q = ag._suffix_vec([10, 11, 12], [30.0, 10.0, 5.0])
d = np.linalg.norm(ag.db_vec - q, axis=1)
brute = set(np.argsort(d)[:10])
part = set(np.argpartition(d, 9)[:10])
q2 = ag._suffix_vec([10, 11, 12], [300.0, 100.0, 50.0])
part2 = set(np.argpartition(np.linalg.norm(ag.db_vec - q2, axis=1), 9)[:10])
rep(brute == part and part2 != part, "4. kNN chính xác trên (hoạt động, KPI); KPI khác -> láng giềng khác")

# 5
cc = cases[3]
k = 8
dn = sum(1 << a for a in cc.acts[:k])
rep(N.NextBestActionAgent._conforms(cc.profile, dn, cc.acts[k:]), "5. BPS: hậu tố thật của ca -> hợp lệ")
rep(not N.NextBestActionAgent._conforms(cc.profile, dn, cc.acts[k:-1]), "5. BPS: hậu tố thiếu hoạt động -> bị loại")
rep(not N.NextBestActionAgent._conforms(cc.profile, dn, [20] + cc.acts[k:-1]), "5. BPS: Conclusion trước -> bị loại")
# ứng viên xét theo KPI tăng dần: dựng DB nhỏ có 2 hậu tố hợp lệ, KPI khác nhau
ag2 = N.NextBestActionAgent(seed=0); ag2.__dict__.update({k_: v for k_, v in ag.__dict__.items() if k_ != "stats"})
ag2.stats = {k_: 0 for k_ in ag.stats}
suf = cc.acts[k:]
alt = suf[:]
i0 = next(i for i in range(1, len(alt)) if alt[i] in BD.valid_actions(cc.profile, dn) and alt[i] != alt[0])
alt[0], alt[i0] = alt[i0], alt[0]
assert N.NextBestActionAgent._conforms(cc.profile, dn, alt)
ag2.db_acts = [tuple(suf), tuple(alt)]
ag2.db_kpi = np.array([500.0, 100.0])
ag2.db_vec = np.stack([ag._suffix_vec(suf, [1] * len(suf)), ag._suffix_vec(alt, [1] * len(alt))])
ag2.db_first = [suf[0], alt[0]]
ag2.k = 2
stc = np.zeros(47); stc[0] = 1 if cc.profile == 0 else 0; stc[1] = 1 if cc.profile == 2 else 0
for a in cc.acts[:k]:
    stc[2 + a] = 1
ag2.observe_context(cc.acts[:k], 10 * ag.threshold, 0.0)
rep(ag2.act(stc, BD.rule_mask(cc.profile, dn)) == alt[0] and ag2.stats["candidate_used"] == 1,
    "5. chọn ứng viên có tổng KPI nhỏ nhất vượt qua BPS")


# 6
class Guard:
    def __init__(self, a):
        self.a, self.bad, self.n = a, 0, 0

    def observe_context(self, **kw):
        self.a.observe_context(**kw)

    def act(self, state, mask, eps=0.0):
        x = self.a.act(state, mask, eps)
        self.n += 1; self.bad += int(mask[x] < 0.5)
        return x


val = lambda a: R.evaluate_on_days("unlimited", a, ES.VALIDATION_SEEDS[:2], 200)["mean_los"]
t0 = time.time()
ag.stats = {k_: 0 for k_ in ag.stats}
res = {}
for kk in N.K_GRID:
    ag.k = kk
    g = Guard(ag)
    res[kk] = R.evaluate_on_days("unlimited", g, ES.VALIDATION_SEEDS[:2], 200)["mean_los"]
    rep(g.bad == 0, f"6. k={kk}: val LoS {res[kk]:.1f}, 0 hành động không hợp lệ")
s = ag.stats
print(f"     can thiệp {s['prescriptive'] / s['decisions']:.1%} quyết định; dùng ứng viên kNN {s['candidate_used']} lần; "
      f"đánh giá 3×2 ngày {time.time() - t0:.0f}s; Random: "
      f"{R.evaluate_on_days('unlimited', None, ES.VALIDATION_SEEDS[:2], 200)['mean_los']:.1f}")
print("KET QUA CHUNG:", "PASS" if ok_all else "FAIL")
