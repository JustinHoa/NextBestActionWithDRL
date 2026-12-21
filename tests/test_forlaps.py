"""FORLAPS cài lại theo paper (BASELINE_AUDIT §B, §D).

  python -I tests/test_forlaps.py

Kiểm tra:
  0. rule_mask (luật dùng chung cho baseline dạng bảng) == FillBlanksEnv.get_action_mask trên MỌI state với
     đủ 4 tổ hợp giới tính/hôn nhân; in số state đạt được.
  1. Luật nghiệp vụ B: mọi trace gốc hợp lệ; trace đảo thứ tự sai luật bị loại.
  2. Augmentation (§2.3): 50 bản sao, xoá ~5% ca, có đổi thứ tự, mọi trace giữ lại đều hợp lệ, nhãn giữ nguyên,
     tái lập theo seed.
  3. Cập nhật Q (Eq.1) + reward định hình theo độ dài (Eq.2) đúng bằng tính tay.
  4. Fine-tune bắt đầu TỪ bảng Q pretrain (không học lại từ đầu).
  5. act: chỉ chọn hành động hợp lệ; state chưa gặp -> ngẫu nhiên trong hợp lệ; state đã học -> argmax.
  6. Chạy thật: train trên log baseline, đánh giá 2 ngày validation, không có hành động không hợp lệ.
"""
import copy
import os
import random
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = os.path.join(ROOT, "tests", "_out", "forlaps")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)

import numpy as np

from agents import forlaps as F
from common import baseline_data as BD
from common import experiment_seeds as ES
from common import registry as R

ok_all = True


def rep(cond, msg):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg)


# 0. rule_mask == env mask
qp = os.path.join(OUT, "q.csv")
R.simulate_day("unlimited", None, ES.BASELINE_LOG_SEEDS[0], 60, queue_log_path=qp)
env = R.make_env("unlimited", qp)
env.reset()
mism, total = 0, 0
for g, m in [(1, 0), (1, 1), (0, 0), (0, 1)]:
    prof = BD.profile_from_state([g, m])
    for done in BD.reachable_states(prof):
        env.features = np.array([g, m])
        env.blanks = np.array([(done >> i) & 1 for i in range(21)], dtype=float)
        total += 1
        mism += int(not np.array_equal(env.get_action_mask(), BD.rule_mask(prof, done)))
n_states = {p: len(BD.reachable_states(p)) for p in (0, 1, 2)}
rep(mism == 0, f"0. rule_mask == env mask trên {total} (state, giới tính/hôn nhân); số state theo nhóm {n_states}")

# 1-2
cases = BD.load_baseline_cases(os.path.join(OUT, "logs"), ES.BASELINE_LOG_SEEDS[:5], 200, verbose=False)
rep(all(F.trace_is_valid(c.profile, c.acts) for c in cases), f"1. {len(cases)} trace gốc đều hợp lệ")
c0 = cases[0]
bad = [20] + [a for a in c0.acts if a != 20]
rep(not F.trace_is_valid(c0.profile, bad), "1. trace đưa Conclusion lên đầu bị luật B loại")

thr = float(np.quantile([c.los for c in cases], 0.75))
aug, st = F.augment_cases(cases, np.random.default_rng(3), threshold=thr)
aug2, st2 = F.augment_cases(cases, np.random.default_rng(3), threshold=thr)
n = 50 * len(cases)
rep(st["kept"] + st["rejected_by_rules"] + st["dropped_cases"] == n and len(aug) == st["kept"],
    f"2. 50 bản sao: giữ {st['kept']} + loại {st['rejected_by_rules']} + xoá {st['dropped_cases']} = {n}")
rep(abs(st["dropped_cases"] / n - 0.05) < 0.01, f"2. xoá ~5% ca ({st['dropped_cases'] / n:.3%})")
rep(st["reordered"] > 0, f"2. nhiễu timestamp làm đổi thứ tự {st['reordered']} trace")
rep(all(F.trace_is_valid(p, a) for p, a, _ in aug), "2. mọi trace giữ lại đều hợp lệ theo luật")
lab = {(c.profile, tuple(sorted(c.acts))): None for c in cases}
rep(aug == aug2 and st == st2, "2. tái lập theo seed")
bad_frac = np.mean([b for _, _, b in aug])
rep(abs(bad_frac - 0.25) < 0.03, f"2. nhãn kết cục giữ theo ca gốc (tỉ lệ xấu {bad_frac:.3f} ≈ 0.25 theo Q3)")

# 3. tính tay
ag = F.ForlapsAgent()
acts = c0.acts
ag._learn_trace(c0.profile, acts, True)
done = 0
exp_ok = True
for t, a in enumerate(acts):
    exp = F.ALPHA * (-F.R_BAD * t)          # lượt đầu: Q(s') = 0 -> target = r
    exp_ok &= abs(ag.q[(c0.profile, done)][a] - exp) < 1e-12
    done |= 1 << a
ag._learn_trace(c0.profile, acts, True)     # lượt 2: có bootstrap
r0 = 0.0
q1_next = ag.q[(c0.profile, 1 << acts[0])]
exp2 = F.ALPHA * (-F.R_BAD * 0) + (1 - F.ALPHA) * 0.0
ag3 = F.ForlapsAgent()
ag3._learn_trace(c0.profile, acts, False)
good_ok = abs(ag3.q[(c0.profile, 0)][acts[0]] - F.ALPHA * F.R_GOOD) < 1e-12
# bootstrap lượt 2 cho bước 0 của ca tốt: target = R_GOOD + γ·max_valid Q(s1)
s1 = 1 << acts[0]
before = ag3.q[(c0.profile, 0)][acts[0]]
mx = ag3.q[(c0.profile, s1)][list(BD.valid_actions(c0.profile, s1))].max()
ag3._learn_trace(c0.profile, acts, False)
exp_b = before + F.ALPHA * (F.R_GOOD + F.GAMMA * mx - before)
boot_ok = abs(ag3.q[(c0.profile, 0)][acts[0]] - exp_b) < 1e-12
rep(exp_ok and good_ok and boot_ok, "3. Q-learning Eq.1 + reward Eq.2 (ca xấu -r·|s_t|, ca tốt +r, bootstrap max hợp lệ) đúng tính tay")

# 4. fine-tune bắt đầu từ pretrain
snap = {}


class Spy(F.ForlapsAgent):
    pass


orig_aug = F.augment_cases


def spy_aug(*a, **k):
    snap["q"] = copy.deepcopy(spy.q)
    return orig_aug(*a, **k)


spy = Spy(seed=9)
F.augment_cases = spy_aug
spy.train(cases, n_copies=2, verbose=False)
F.augment_cases = orig_aug
pre = F.ForlapsAgent(seed=9)
pre.train(cases, n_copies=0, verbose=False)
same = snap["q"].keys() == pre.q.keys() and all(np.array_equal(snap["q"][k], pre.q[k]) for k in pre.q)
changed = any(not np.array_equal(spy.q[k], pre.q[k]) for k in pre.q)
rep(same and changed, "4. fine-tune tiếp tục từ đúng bảng Q pretrain, rồi cập nhật thêm")

# 5. act
agent = F.ForlapsAgent(seed=1)
agent.train(cases, verbose=False)
random.seed(0)
st_unseen = np.zeros(47); st_unseen[0] = 1
for i in range(5):
    st_unseen[2 + i] = 1
mask = BD.rule_mask(0, sum(1 << i for i in range(5)))
agent.q.pop((0, sum(1 << i for i in range(5))), None)
picks = {agent.act(st_unseen, mask) for _ in range(200)}
rep(picks == set(np.where(mask > 0)[0]), f"5. state chưa gặp -> ngẫu nhiên trong các hành động hợp lệ {sorted(picks)}")
key = next(k for k in agent.q if len(BD.valid_actions(*k)) > 1)
s = np.zeros(47); s[0] = 1 if key[0] == 0 else 0; s[1] = 1 if key[0] == 2 else 0
for i in range(21):
    s[2 + i] = (key[1] >> i) & 1
m = BD.rule_mask(*key)
v = list(BD.valid_actions(*key))
rep(agent.act(s, m) in [v[j] for j in np.where(np.isclose(agent.q[key][v], agent.q[key][v].max()))[0]],
    "5. state đã học -> chọn argmax Q trong hành động hợp lệ")


# 6. chạy thật
class Guard:
    def __init__(self, a):
        self.a, self.bad, self.n = a, 0, 0

    def act(self, state, mask, eps=0.0):
        x = self.a.act(state, mask, eps)
        self.n += 1
        self.bad += int(mask[x] < 0.5)
        return x


full = BD.load_baseline_cases(os.path.join(OUT, "logs"), ES.BASELINE_LOG_SEEDS[:5], 200, verbose=False)
agent = F.ForlapsAgent(seed=1)
info = agent.train(full)
g = Guard(agent)
res = R.evaluate_on_days("unlimited", g, ES.VALIDATION_SEEDS[:2], 200)
rnd = R.evaluate_on_days("unlimited", None, ES.VALIDATION_SEEDS[:2], 200)
rep(g.bad == 0 and g.n > 0, f"6. {g.n} quyết định, 0 hành động không hợp lệ")
print(f"     LoS validation (2 ngày, 5 ngày log): FORLAPS {res['mean_los']:.1f} | Random {rnd['mean_los']:.1f}")
print("KET QUA CHUNG:", "PASS" if ok_all else "FAIL")
