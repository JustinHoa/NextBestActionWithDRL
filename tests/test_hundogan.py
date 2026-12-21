"""Hundogan QL/SARSA cài lại theo paper (BASELINE_AUDIT §B, §D).

  python -I tests/test_hundogan.py

Kiểm tra:
  1. MDP bậc 1 từ log (Algorithm 1): state (nhóm BN, tập đã làm), không có LA; P theo tần suất; reward = -thời lượng TB.
  2. MDP nhỏ có đáp án tay: QL (ε=1) hội tụ về Q* (giá trị tối ưu); SARSA (ε=1) hội tụ về Q của policy ngẫu nhiên
     -> khác QL đúng lý thuyết (on-policy vs off-policy). Huấn luyện là ONLINE trong MDP (không phát lại log).
  3. Quy trình tinh chỉnh §5.4: tuần tự γ -> ε -> α (5+5+5 cấu hình), rồi 3 agent; chọn đúng argmin validation.
  4. act: state đã học -> argmax trong hành động hợp lệ; chưa gặp -> ngẫu nhiên hợp lệ.
  5. Chạy thật: tinh chỉnh trên 2 ngày validation (log 5 ngày), 0 hành động không hợp lệ.
"""
import os
import random
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = os.path.join(ROOT, "tests", "_out", "hundogan")
shutil.rmtree(OUT, ignore_errors=True)

import numpy as np

from agents import hundogan_agent as H
from agents.learning_to_act_agent import START, LogMDP
from common import baseline_data as BD
from common import experiment_seeds as ES
from common import registry as R

ok_all = True


def rep(cond, msg):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg)


# 1
cases = BD.load_baseline_cases(os.path.join(OUT, "logs"), ES.BASELINE_LOG_SEEDS[:5], 200, verbose=False)
mdp = LogMDP(cases, use_last=False)
rep(all(s[2] == START for s in mdp.actions) and all(s2[2] == START for d in mdp.count.values() for s2 in d),
    f"1. MDP bậc 1: state (nhóm, tập đã làm), không có LA ({len(mdp.actions)} state không kết thúc)")
c = cases[0]
s = (c.profile, 0, START)
r0 = [cc.step_durations[0] for cc in cases if cc.profile == c.profile]
rep(abs(mdp.reward[(s, c.acts[0])] + np.mean(r0)) < 1e-9 and list(mdp.count[(s, 0)]) == [(c.profile, 1, START)],
    "1. reward = -thời lượng bước TB; chuyển trạng thái đúng")

# 2. MDP nhỏ
mk = lambda acts, d: BD.Case("x", 0, acts, d, d, 0.0, float(sum(d)), 0)
tiny = LogMDP([mk([0, 1, 2], [1, 1, 1]), mk([0, 2, 1], [1, 5, 5])], use_last=False)
s0, s1 = (0, 0, START), (0, 1, START)
qql = H.train_tabular(tiny, "QL", alpha=0.1, gamma=1.0, eps=1.0, episodes=5000, seed=0)
qsa = H.train_tabular(tiny, "SARSA", alpha=0.02, gamma=1.0, eps=1.0, episodes=20000, seed=0)
rep(abs(qql[s0][0] + 3) < 0.05 and abs(qql[s1][1] + 2) < 0.05 and abs(qql[s1][2] + 10) < 0.05,
    f"2. QL hội tụ Q*: Q(s0)={qql[s0][0]:.3f} (đáp án -3), Q(s1,·)=({qql[s1][1]:.2f},{qql[s1][2]:.2f}) (-2,-10)")
rep(abs(qsa[s0][0] + 7) < 0.5,
    f"2. SARSA (ε=1) hội tụ Q của policy ngẫu nhiên: Q(s0)={qsa[s0][0]:.2f} (đáp án -7) ≠ QL (-3)")

# 3. quy trình tinh chỉnh
calls = []


def fake_val(ag):
    v = (ag.gamma - 0.6) ** 2 + (ag.eps - 0.3) ** 2 + (ag.alpha - 0.4) ** 2 + 1e-4 * random.random()
    calls.append((ag.alpha, ag.gamma, ag.eps, v))
    return v


best = H.tune_and_train(cases, "QL", fake_val, seed=0, episodes=200, verbose=False)
log = best.info["tuning_log"]
g_stage, e_stage, a_stage, cand = log[:5], log[5:10], log[10:15], log[15:]
seq_ok = (all(x["alpha"] == 0.1 and x["eps"] == 0.1 for x in g_stage) and [x["gamma"] for x in g_stage] == H.GRID
          and all(x["gamma"] == 0.6 and x["alpha"] == 0.1 for x in e_stage)
          and all(x["gamma"] == 0.6 and x["eps"] == 0.3 for x in a_stage))
rep(len(log) == 18 and seq_ok, "3. tinh chỉnh tuần tự γ (α=ε=0.1) -> ε (γ tốt nhất) -> α, rồi 3 agent: 18 lần đánh giá")
rep((best.gamma, best.eps, best.alpha) == (0.6, 0.3, 0.4) and best.info["best_val_los"] == min(x["val_los"] for x in cand),
    "3. chọn đúng tham số argmin validation và agent tốt nhất trong 3")

# 4. act
ag = H.HundoganAgent(algo="QL").fit(mdp, episodes=2000)
key = next(k for k, qs in ag.q.items() if len(qs) > 1)
st = np.zeros(47); st[0] = 1 if key[0] == 0 else 0; st[1] = 1 if key[0] == 2 else 0
for i in range(21):
    st[2 + i] = key[1] >> i & 1
m = BD.rule_mask(key[0], key[1])
best_a = max(ag.q[key], key=ag.q[key].get)
rep(ag.act(st, m) in [a for a in ag.q[key] if ag.q[key][a] == ag.q[key][best_a]], "4. state đã học -> argmax Q")
ag.q.pop(key)
random.seed(0)
picks = {ag.act(st, m) for _ in range(300)}
rep(picks <= set(np.where(m > 0)[0]) and len(picks) > 1, "4. state chưa gặp -> ngẫu nhiên trong hành động hợp lệ")


# 5. chạy thật
class Guard:
    def __init__(self, a):
        self.a, self.bad, self.n = a, 0, 0

    def act(self, state, mask, eps=0.0):
        x = self.a.act(state, mask, eps)
        self.n += 1; self.bad += int(mask[x] < 0.5)
        return x


val = lambda a: R.evaluate_on_days("unlimited", a, ES.VALIDATION_SEEDS[:2], 200)["mean_los"]
for algo in ("QL", "SARSA"):
    b = H.tune_and_train(cases, algo, val, seed=0, verbose=False)
    g = Guard(b)
    los = R.evaluate_on_days("unlimited", g, ES.VALIDATION_SEEDS[:2], 200)["mean_los"]
    rep(g.bad == 0 and abs(los - b.info["best_val_los"]) < 1e-9,
        f"5. {algo}: chọn α={b.alpha} γ={b.gamma} ε={b.eps}; val LoS {los:.1f} (tái lập), 0 hành động không hợp lệ")
rnd = R.evaluate_on_days("unlimited", None, ES.VALIDATION_SEEDS[:2], 200)["mean_los"]
print(f"     Random trên cùng 2 ngày: {rnd:.1f}")
print("KET QUA CHUNG:", "PASS" if ok_all else "FAIL")
