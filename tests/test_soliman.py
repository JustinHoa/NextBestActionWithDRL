"""Soliman QL/DQN cài lại theo paper (BASELINE_AUDIT §B, §D).

  python -I tests/test_soliman.py

Kiểm tra:
  1. Xác suất chuyển từ log (§3.5): tổng = 1 mỗi state, đúng tần suất; mọi cạnh trong log hợp lệ theo luật quy trình.
  2. Reward đúng bảng của paper: QL (-1 / xác suất / +10), DQN (-10 / -10 / +0.1 / +100); "không hợp lệ" =
     không có trong log -> phạt + đứng yên (kể cả khi luật quy trình cho phép).
  3. Episode bị cắt ở MAX_STEPS khi chọn mãi hành động không hợp lệ.
  4. ε = max(0.01, e^(-0.001·ep)); cập nhật QL đúng tính tay; huấn luyện KHÔNG mask.
  5. DQN: buffer 128 = batch 128; mạng target sao chép đúng mỗi 10 episode.
  6. Khi chạy: chỉ chọn hành động hợp lệ; nam có gia đình/độc thân -> cùng vector state.
  7. Chạy thật: QL 4000 episode × 3 ứng viên, DQN 4000 episode × 1 (đo thời gian), đánh giá trên 2 ngày validation.
"""
import os
import random
import shutil
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = os.path.join(ROOT, "tests", "_out", "soliman")
shutil.rmtree(OUT, ignore_errors=True)

import numpy as np
import torch

from agents import soliman_dqn_agent as S
from common import baseline_data as BD
from common import experiment_seeds as ES
from common import registry as R
from common import soliman_env as E

ok_all = True


def rep(cond, msg):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg)


cases = BD.load_baseline_cases(os.path.join(OUT, "logs"), ES.BASELINE_LOG_SEEDS[:5], 200, verbose=False)
P = E.transition_probs(cases)

# 1
cnt = {}
for c in cases:
    d = 0
    for a in c.acts:
        cnt.setdefault((c.profile, d), {}).setdefault(a, 0)
        cnt[(c.profile, d)][a] += 1
        d |= 1 << a
freq_ok = all(abs(P[k][a] - n / sum(v.values())) < 1e-12 for k, v in cnt.items() for a, n in v.items())
rep(freq_ok and all(abs(sum(v.values()) - 1) < 1e-9 for v in P.values()), f"1. xác suất chuyển đúng tần suất ({len(P)} state)")
rep(all(a in BD.valid_actions(*k) for k, v in P.items() for a in v), "1. mọi cạnh trong log hợp lệ theo luật quy trình")

# 2
key = next(k for k, v in P.items() if len(v) >= 2 and len(set(v.values())) >= 2
           and len(BD.valid_actions(*k)) > len(v))
probs = P[key]
best_a = max(probs, key=probs.get); other_a = min(probs, key=probs.get)
unseen_ok = next(a for a in BD.valid_actions(*key) if a not in probs)       # luật cho phép nhưng log chưa có
rule_bad = next(a for a in range(21) if a not in BD.valid_actions(*key))


def at(env, k):
    env.reset(); env.profile, env.done_bits = k
    return env


ql, dq = E.SolimanEnv(cases, "QL"), E.SolimanEnv(cases, "DQN")
r_q_valid = at(ql, key).step(other_a)[1]
s_inv, r_q_inv, _, info = at(ql, key).step(unseen_ok)
stay = (ql.profile, ql.done_bits) == key and not info["valid"]
r_q_bad = at(ql, key).step(rule_bad)[1]
rep(abs(r_q_valid - probs[other_a]) < 1e-12 and r_q_inv == -1 and r_q_bad == -1 and stay,
    f"2. QL: hợp lệ = xác suất ({r_q_valid:.3f}); không có trong log -1 (kể cả luật cho phép) và đứng yên")
rep(at(dq, key).step(best_a)[1] == 0.1 and at(dq, key).step(other_a)[1] == -10 and at(dq, key).step(unseen_ok)[1] == -10,
    "2. DQN: xác suất cao nhất +0.1, hợp lệ khác -10, không có trong log -10")
fin = next(k for k, v in P.items() if any((k[1] | 1 << a) == BD.required_bits(k[0]) for a in v))
a_fin = next(a for a in P[fin] if (fin[1] | 1 << a) == BD.required_bits(fin[0]))
_, rq, dqd, _ = at(ql, fin).step(a_fin)
_, rd, ddd, _ = at(dq, fin).step(a_fin)
rep(rq == 10 and rd == 100 and dqd and ddd, "2. tới đích: QL +10, DQN +100, kết thúc episode")

# 3
env = E.SolimanEnv(cases, "QL"); env.reset()
n, done = 0, False
while not done:
    _, _, done, info = env.step(20 if env.done_bits == 0 else 0)
    n += 1
rep(n == E.MAX_STEPS and info["truncated"], f"3. cắt episode ở {E.MAX_STEPS} bước khi chọn mãi hành động không hợp lệ")

# 4
rep(S.eps_at(0) == 1.0 and abs(S.eps_at(1000) - np.exp(-1)) < 1e-12 and S.eps_at(10 ** 6) == 0.01, "4. lịch ε đúng Eq.1")
orig = S.eps_at
S.eps_at = lambda ep: 0.0
ag = S.SolimanQLAgent(seed=0).fit(E.SolimanEnv(cases, "QL", seed=0), episodes=1)
S.eps_at = orig
q0 = [ag.q[k][0] for k in ag.q if k[1] == 0]
rep(len(q0) == 1 and abs(q0[0] - 0.1 * (1.0 + 0.99 * 0.0)) < 1e-12,
    "4. QL tính tay: Q(s0, Registration) = α·(xác suất 1 + γ·0) = 0.1; huấn luyện chọn trên cả 21 hành động (không mask)")

# 5
dqn = S.SolimanDQNAgent(seed=0)
rep(dqn.memory.maxlen == 128 and dqn.batch_size == 128, "5. buffer 128, batch 128")
copies = []
orig_lsd = dqn.target_net.load_state_dict
dqn.target_net.load_state_dict = lambda sd: (copies.append(1), orig_lsd(sd))[1]
dqn.fit(E.SolimanEnv(cases, "DQN", seed=0), episodes=25)
rep(len(copies) == 2, f"5. sao chép mạng target mỗi 10 episode (25 episode -> {len(copies)} lần)")

# 6
qa = S.SolimanQLAgent(seed=0).fit(E.SolimanEnv(cases, "QL", seed=0), episodes=300)
s1 = np.zeros(47); s1[0] = 1; s1[1] = 0
for i in range(5):
    s1[2 + i] = 1
s2 = s1.copy(); s2[1] = 1
m = BD.rule_mask(0, 31)
rep(np.array_equal(S._canonical(s1), S._canonical(s2)), "6. nam có gia đình/độc thân -> cùng vector state")
random.seed(0)
rep(all(m[qa.act(s1, m)] > 0.5 and m[dqn.act(s2, m)] > 0.5 for _ in range(50)), "6. khi chạy chỉ chọn hành động hợp lệ")


# 7
class Guard:
    def __init__(self, a):
        self.a, self.bad, self.n = a, 0, 0

    def act(self, state, mask, eps=0.0):
        x = self.a.act(state, mask, eps)
        self.n += 1; self.bad += int(mask[x] < 0.5)
        return x


val = lambda a: R.evaluate_on_days("unlimited", a, ES.VALIDATION_SEEDS[:2], 200)["mean_los"]
t0 = time.time()
bq = S.train_soliman(cases, "QL", val, seed=0, verbose=False)
tq = time.time() - t0
t0 = time.time()
bd = S.train_soliman(cases, "DQN", val, seed=0, n_candidates=1, verbose=False)
td = time.time() - t0
for name, b in (("QL", bq), ("DQN", bd)):
    g = Guard(b)
    los = R.evaluate_on_days("unlimited", g, ES.VALIDATION_SEEDS[:2], 200)["mean_los"]
    rep(g.bad == 0 and abs(los - b.info["best_val_los"]) < 1e-9,
        f"7. Soliman{name}: val LoS {los:.1f} (tái lập), 0 hành động không hợp lệ")
print(f"     thời gian: QL 3 ứng viên {tq:.0f}s | DQN 1 ứng viên {td:.0f}s; Random cùng 2 ngày: "
      f"{R.evaluate_on_days('unlimited', None, ES.VALIDATION_SEEDS[:2], 200)['mean_los']:.1f}")
print("KET QUA CHUNG:", "PASS" if ok_all else "FAIL")
