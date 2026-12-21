"""Soliman et al. (2025) — Q-learning (bảng) và DQN trên môi trường dựng từ log (common/soliman_env.py).
Cài lại theo paper gốc (BASELINE_AUDIT §B, §D).

Theo paper:
 - ε thích nghi: ε = max(ε_min, exp(-0.001·episode)) (Eq.1), 4000 episode, Q-table khởi tạo 0.
 - QL: Q(s,a) += α·(r + γ·max_a' Q(s',a') − Q(s,a)) (Bellman). α, γ, ε_min paper không nêu -> α=0.1, γ=0.99, ε_min=0.01.
 - DQN (§4.2, Table 9): mạng 3 lớp tuyến tính (in, 32) (32, 32) (32, out) — ở đây 23→32→32→21;
   experience replay "buffer size 128, batch 128" (theo đúng câu chữ paper), mạng target sao chép mỗi 10 episode,
   target y = r + γ·max_a' Q_target(s',a') (Eq.4), MSE + gradient descent (Adam, lr 1e-3 — paper không nêu).
 - Huấn luyện KHÔNG mask: hành động không hợp lệ bị phạt bởi môi trường (paper).
Khi chạy trong simulator (đánh giá): chọn argmax trong các hành động hợp lệ của quy trình (bắt buộc để so sánh công bằng
với mọi phương pháp khác; ghi rõ trong paper). Vector state tự chuẩn hoá theo nhóm bệnh nhân (nam: hôn nhân = 0).
Như mọi baseline: huấn luyện 3 agent (seed khác nhau), chọn agent tốt nhất trên ngày VALIDATION.
"""
import pickle
import random
from collections import deque
from typing import Callable, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.baseline_data import Case, done_bits_from_state, profile_from_state
from common.soliman_env import SolimanEnv, encode

EPISODES = 4000
EPS_DECAY = 0.001
EPS_MIN = 0.01
N_CANDIDATES = 3
SOLIMAN_STATE_SIZE = 23


def eps_at(episode: int) -> float:
    return max(EPS_MIN, float(np.exp(-EPS_DECAY * episode)))


def _canonical(state) -> np.ndarray:
    return encode(profile_from_state(state), done_bits_from_state(state))


def _masked_argmax(values: np.ndarray, mask) -> int:
    valid = np.where(np.asarray(mask) > 0.5)[0]
    if len(valid) == 0:
        return 0
    v = values[valid]
    return int(random.choice(list(valid[np.isclose(v, v.max())])))


class SolimanQLAgent:
    def __init__(self, state_size: int = 47, action_size: int = 21, seed: int = 0,
                 alpha: float = 0.1, gamma: float = 0.99):
        self.action_size, self.seed, self.alpha, self.gamma = action_size, seed, alpha, gamma
        self.q: dict = {}
        self.info: dict = {}

    def _row(self, key):
        if key not in self.q:
            self.q[key] = np.zeros(self.action_size)
        return self.q[key]

    def fit(self, env: SolimanEnv, episodes: int = EPISODES) -> "SolimanQLAgent":
        rng = np.random.default_rng(self.seed)
        rewards = []
        for ep in range(episodes):
            env.reset()
            eps, total, done = eps_at(ep), 0.0, False
            while not done:
                s = env.key()
                row = self._row(s)
                a = int(rng.integers(self.action_size)) if rng.random() < eps else int(np.argmax(row))
                _, r, done, info = env.step(a)
                target = r if (done and not info["truncated"]) else r + self.gamma * self._row(env.key()).max()
                row[a] += self.alpha * (target - row[a])
                total += r
            rewards.append(total)
        self.info = {"episodes": episodes, "final_reward_mean_100": float(np.mean(rewards[-100:]))}
        return self

    def act(self, state, mask, eps: float = 0.0) -> int:
        row = self.q.get((profile_from_state(state), done_bits_from_state(state)))
        if row is None:
            row = np.zeros(self.action_size)
        return _masked_argmax(row, mask)

    def save(self, filename: str) -> None:
        with open(filename, "wb") as f:
            pickle.dump({"q": self.q, "alpha": self.alpha, "gamma": self.gamma, "info": self.info}, f)

    def load(self, filename: str) -> None:
        with open(filename, "rb") as f:
            d = pickle.load(f)
        self.q, self.alpha, self.gamma, self.info = d["q"], d["alpha"], d["gamma"], d["info"]


class _QNet(nn.Module):
    def __init__(self, state_size: int, action_size: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(state_size, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                                 nn.Linear(32, action_size))

    def forward(self, x):
        return self.net(x)


class SolimanDQNAgent:
    def __init__(self, action_size: int = 21, lr: float = 1e-3, gamma: float = 0.99, batch_size: int = 128,
                 buffer_size: int = 128, target_update_freq: int = 10, seed: int = 0):
        self.state_size, self.action_size, self.gamma = SOLIMAN_STATE_SIZE, action_size, gamma
        self.batch_size, self.target_update_freq, self.seed = batch_size, target_update_freq, seed
        torch.manual_seed(seed)
        self.q_net = _QNet(self.state_size, action_size)
        self.target_net = _QNet(self.state_size, action_size)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.memory: deque = deque(maxlen=buffer_size)
        self.info: dict = {}

    def _q(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.q_net(torch.as_tensor(x, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()

    def _learn(self, rng: np.random.Generator) -> float:
        idx = rng.choice(len(self.memory), size=self.batch_size, replace=False)
        s, a, r, s2, d = zip(*[self.memory[i] for i in idx])
        s = torch.as_tensor(np.array(s)); s2 = torch.as_tensor(np.array(s2))
        a = torch.as_tensor(a, dtype=torch.long).unsqueeze(1)
        r = torch.as_tensor(r, dtype=torch.float32); d = torch.as_tensor(d, dtype=torch.float32)
        cur = self.q_net(s).gather(1, a).squeeze(1)
        with torch.no_grad():
            y = r + (1.0 - d) * self.gamma * self.target_net(s2).max(1)[0]     # Eq.4
        loss = F.mse_loss(cur, y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def fit(self, env: SolimanEnv, episodes: int = EPISODES) -> "SolimanDQNAgent":
        rng = np.random.default_rng(self.seed)
        rewards = []
        for ep in range(episodes):
            s = env.reset()
            eps, total, done = eps_at(ep), 0.0, False
            while not done:
                a = int(rng.integers(self.action_size)) if rng.random() < eps else int(np.argmax(self._q(s)))
                s2, r, done, info = env.step(a)
                self.memory.append((s, a, r, s2, float(done and not info["truncated"])))
                if len(self.memory) >= self.batch_size:
                    self._learn(rng)
                s, total = s2, total + r
            rewards.append(total)
            if (ep + 1) % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.q_net.state_dict())
        self.info = {"episodes": episodes, "final_reward_mean_100": float(np.mean(rewards[-100:]))}
        return self

    def act(self, state, mask, eps: float = 0.0) -> int:
        return _masked_argmax(self._q(_canonical(state)), mask)

    def save(self, filename: str) -> None:
        torch.save({"q": self.q_net.state_dict(), "info": self.info}, filename)

    def load(self, filename: str) -> None:
        d = torch.load(filename, weights_only=False)
        self.q_net.load_state_dict(d["q"])
        self.target_net.load_state_dict(d["q"])
        self.info = d["info"]


def train_soliman(cases: List[Case], algo: str, validate: Optional[Callable] = None, seed: int = 0,
                  episodes: int = EPISODES, n_candidates: int = N_CANDIDATES, verbose: bool = True):
    """Huấn luyện n_candidates agent (seed khác nhau), chọn agent có LoS validation nhỏ nhất."""
    assert algo in ("QL", "DQN")
    best, best_v, log = None, None, []
    for k in range(n_candidates):
        s = seed + 1000 * k
        env = SolimanEnv(cases, algo, seed=s)
        ag = (SolimanQLAgent(seed=s) if algo == "QL" else SolimanDQNAgent(seed=s)).fit(env, episodes)
        v = float(validate(ag)) if validate else float(k)
        log.append({"seed": s, "val_los": v, **ag.info})
        if verbose:
            print(f"  Soliman{algo} candidate seed={s}: val LoS {v:.2f}")
        if best_v is None or v < best_v:
            best, best_v = ag, v
    best.info = {**best.info, "best_val_los": best_v, "candidates": log}
    return best
