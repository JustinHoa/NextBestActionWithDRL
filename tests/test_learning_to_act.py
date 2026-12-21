"""LearningToAct cài lại theo Branchi et al. 2022 (BASELINE_AUDIT §B, §D).

  python -I tests/test_learning_to_act.py

Kiểm tra:
  1. MDP từ log: cạnh = (s, a) quan sát được; reward = -thời lượng bước trung bình (đúng từng cạnh);
     chuyển trạng thái đúng ⟨LA, HF, EF⟩; MDP đóng (mọi state đích hoặc có cạnh ra, hoặc là kết thúc đủ hoạt động).
  2. Policy iteration MC lặp NHIỀU vòng và hội tụ (policy không đổi 3 vòng liên tiếp).
  3. Giá trị policy học được gần tối ưu chính xác của MDP (giải bằng quy hoạch động), và tốt hơn cách làm cũ
     (Q của policy Random rồi greedy 1 lần).
  4. act: dùng LA từ ngữ cảnh (G5); state chưa có -> ngẫu nhiên hợp lệ.
  5. Chạy thật trên 2 ngày validation: không có hành động không hợp lệ.
"""
import os
import random
import shutil
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = os.path.join(ROOT, "tests", "_out", "lta")
shutil.rmtree(OUT, ignore_errors=True)
sys.setrecursionlimit(10000)

import numpy as np

from agents import learning_to_act_agent as L
from common import baseline_data as BD
from common import experiment_seeds as ES
from common import registry as R

ok_all = True


def rep(cond, msg):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg)


cases = BD.load_baseline_cases(os.path.join(OUT, "logs"), ES.BASELINE_LOG_SEEDS[:5], 200, verbose=False)
mdp = L.LogMDP(cases)

# 1
dsum, dn, edges = defaultdict(float), defaultdict(int), set()
trans_ok = True
for c in cases:
    s = (c.profile, 0, L.START)
    for a, d in zip(c.acts, c.step_durations):
        s2 = (c.profile, s[1] | 1 << a, a)
        edges.add((s, a)); dsum[(s, a)] += d; dn[(s, a)] += 1
        trans_ok &= list(mdp.count[(s, a)]) == [s2]
        s = s2
rep(edges == set(mdp.count) and trans_ok, f"1. {len(edges)} cạnh = (s,a) quan sát được; chuyển trạng thái ⟨LA,HF,EF⟩ đúng")
rep(all(abs(mdp.reward[k] + dsum[k] / dn[k]) < 1e-9 for k in edges), "1. reward cạnh = -thời lượng bước trung bình")
closed = all((not mdp.is_terminal(s2)) or s2[1] == BD.required_bits(s2[0])
             for nxt in mdp.count.values() for s2 in nxt)
rep(closed, "1. MDP đóng: state đích có cạnh ra hoặc đã đủ mọi hoạt động bắt buộc")

# 2
agent = L.LearningToActAgent(seed=0)
info = agent.train(cases, verbose=False)
rep(info["iterations"] > 2 and info["converged"],
    f"2. MC policy iteration {info['iterations']} vòng, hội tụ; số thay đổi mỗi vòng {info['changes_per_iter']}")

# 3. tối ưu chính xác bằng DP (MDP tất định)
memo = {}


def v_opt(s):
    if mdp.is_terminal(s):
        return 0.0
    if s not in memo:
        memo[s] = max(mdp.reward[(s, a)] + v_opt(next(iter(mdp.count[(s, a)]))) for a in mdp.actions[s])
    return memo[s]


def v_pol(pol, s):
    tot = 0.0
    while not mdp.is_terminal(s):
        a = pol[s]
        tot += mdp.reward[(s, a)]
        s = next(iter(mdp.count[(s, a)]))
    return tot


def expected(fn):
    return sum(p * fn(s) for s, p in zip(mdp.init_states, mdp.init_p))


opt = expected(v_opt)
learned = expected(lambda s: v_pol(agent.policy, s))
# Cách cũ: Q của policy Random (trung bình return trên log) rồi greedy một lần
qs, qn = defaultdict(float), defaultdict(int)
for c in cases:
    s, traj = (c.profile, 0, L.START), []
    for a, d in zip(c.acts, c.step_durations):
        traj.append((s, a, -d)); s = (c.profile, s[1] | 1 << a, a)
    g = 0.0
    for s_, a_, r_ in reversed(traj):
        g += r_; qs[(s_, a_)] += g; qn[(s_, a_)] += 1
old = {s: max(acts, key=lambda a: qs[(s, a)] / qn[(s, a)]) for s, acts in mdp.actions.items()}
old_v = expected(lambda s: v_pol(old, s))
rnd_v = -float(np.mean([c.los for c in cases]))
print(f"     LoS kỳ vọng trong MDP: tối ưu {-opt:.1f} | LTA mới {-learned:.1f} | cách cũ (1 bước) {-old_v:.1f} | log Random {-rnd_v:.1f}")
rep(abs(learned - opt) < 1e-6, "3. policy học được đạt ĐÚNG tối ưu chính xác của MDP (so với DP)")
rep(learned > old_v, "3. tốt hơn cách làm cũ (chỉ 1 bước cải thiện policy)")

# 4
s_key = next(s for s in agent.policy if s[2] != L.START and len(mdp.actions[s]) > 1)
prof, done, last = s_key
st = np.zeros(47); st[0] = 1 if prof == 0 else 0; st[1] = 1 if prof == 2 else 0
for i in range(21):
    st[2 + i] = done >> i & 1
mask = BD.rule_mask(prof, done)
agent.observe_context([last], 0.0, 0.0)
rep(agent.act(st, mask) == agent.policy[s_key], "4. dùng LA từ ngữ cảnh để tra policy")
agent.observe_context([], 0.0, 0.0)
random.seed(1)
picks = {agent.act(st, mask) for _ in range(300)}
rep(picks <= set(np.where(mask > 0)[0]) and len(picks) > 1, "4. state không có trong MDP -> ngẫu nhiên trong hành động hợp lệ")


# 5
class Guard:
    def __init__(self, a):
        self.a, self.bad, self.n = a, 0, 0

    def observe_context(self, **kw):
        self.a.observe_context(**kw)

    def act(self, state, mask, eps=0.0):
        x = self.a.act(state, mask, eps)
        self.n += 1; self.bad += int(mask[x] < 0.5)
        return x


g = Guard(agent)
res = R.evaluate_on_days("unlimited", g, ES.VALIDATION_SEEDS[:2], 200)
rnd = R.evaluate_on_days("unlimited", None, ES.VALIDATION_SEEDS[:2], 200)
rep(g.bad == 0 and g.n > 0, f"5. {g.n} quyết định, 0 hành động không hợp lệ")
print(f"     LoS validation (2 ngày, log 5 ngày): LearningToAct {res['mean_los']:.1f} | Random {rnd['mean_los']:.1f}")
print("KET QUA CHUNG:", "PASS" if ok_all else "FAIL")
