"""D22 (thử nghiệm) — reward theo thời gian thực ở env unlimited.

  python -I tests/test_reward_time.py

  1. reward_mode="time": mỗi bước reward = −(thời gian trôi qua của bước)/10, tổng episode = −total_time/10
     (kể cả chờ kết quả XN trước Conclusion).
  2. reward_mode="paper" (mặc định): giống hệt trước khi sửa (cùng seed -> cùng state/reward/thời gian).
  3. Hai chế độ cùng seed + cùng hành động -> cùng quỹ đạo state (chỉ khác reward).
  4. Pipeline: --reward time ghi vào config, chặn ngoài unlimited; chạy 1 generation thu nhỏ được.
"""
import os
import random
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = os.path.join(ROOT, "tests", "_out", "reward_time")
shutil.rmtree(OUT, ignore_errors=True)

import numpy as np

from common import experiment_seeds as ES
from common import pipeline as P
from common import registry as R
from common.env import TIME_REWARD_SCALE

ok_all = True


def rep(cond, msg):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg)


qlog = os.path.join(OUT, "q.csv")
os.makedirs(OUT, exist_ok=True)
R.simulate_day("unlimited", None, ES.datagen_seed(9, 0), 200, queue_log_path=qlog)


def episode(mode, seed, actions=None):
    random.seed(seed); np.random.seed(seed)
    env = R.make_env("unlimited", qlog)
    env.reward_mode = mode
    random.seed(seed); np.random.seed(seed)
    s = env.reset()
    rng = np.random.default_rng(seed)
    traj, acts, i = [], [], 0
    while True:
        m = env.get_action_mask()
        a = actions[i] if actions else int(rng.choice(np.where(m == 1)[0]))
        t0 = env.total_time
        s2, r, d = env.step(a)
        traj.append((s.copy(), a, r, env.total_time - t0))
        acts.append(a); s = s2; i += 1
        if d:
            return traj, acts, env.total_time


ok1 = ok3 = True
n_lab = 0
for sd in range(30):
    tr, acts, T = episode("time", sd)
    ok1 &= all(abs(r + dt / TIME_REWARD_SCALE) < 1e-9 for _, _, r, dt in tr)
    ok1 &= abs(sum(r for _, _, r, _ in tr) + T / TIME_REWARD_SCALE) < 1e-6
    n_lab += any(a == 20 and dt > 0 for _, a, _, dt in tr)
    tp, _, Tp = episode("paper", sd, acts)
    ok3 &= Tp == T and all(np.array_equal(x[0], y[0]) for x, y in zip(tr, tp))
rep(ok1, f"1. time: reward bước = −Δt/10, tổng = −LoS/10 (30 episode)")
rep(ok3, "3. cùng seed + cùng hành động -> cùng state/thời gian ở 2 chế độ (chỉ khác reward)")

# 2. paper không đổi: so với công thức Eq.1/Eq.2 tính lại
from common.env_common import terminal_reward
tr, _, T = episode("paper", 5)
rep(abs(tr[-1][2] - terminal_reward(T)) < 1e-9 and all(r < 10 for _, _, r, _ in tr[:-1]),
    f"2. paper (mặc định): bước cuối = terminal_reward(T) = {tr[-1][2]:.2f}, các bước = Eq.1")

# 4. pipeline
try:
    P.run_training("static", "DQN", 1, out_root=OUT, reward_mode="time", max_gens=1, episodes_scale=0.01, verbose=False)
    rep(False, "4. reward time ngoài unlimited phải bị chặn")
except AssertionError:
    rep(True, "4. reward time ngoài unlimited -> bị chặn")
p = P.run_training("unlimited", "DQN", 1, out_root=OUT, reward_mode="time", max_gens=1, episodes_scale=0.02,
                   ckpt_every=40, val_seeds=ES.VALIDATION_SEEDS[:1], test_seeds=ES.TEST_SEEDS[:1], verbose=False)
import json
cfg = json.load(open(os.path.join(P.run_dir("unlimited", "DQN", 1, 200, OUT), "config.json"), encoding="utf-8"))
rep(cfg["reward_mode"] == "time" and p["final"]["best_gen"] == 1,
    f"4. pipeline --reward time: config ghi reward_mode, 1 gen thu nhỏ chạy xong (val {p['final']['val_los']:.1f})")
print("KET QUA CHUNG:", "PASS" if ok_all else "FAIL")
