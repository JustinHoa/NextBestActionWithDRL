"""LearningToAct (Branchi et al., 2022) — cài đặt lại theo paper gốc (BASELINE_AUDIT, 2026-11-30).

Kiến trúc 3 pha của paper (Fig.1):
 1. Preprocessing / MDP generator: phát lại các trace trong log để dựng đồ thị MDP.
    State ⟨LA, HF, EF⟩ chuyển thể: LA = hoạt động vừa xong, HF = tập hoạt động đã làm, EF = nhóm bệnh nhân
    (giới tính/hôn nhân, quyết định các hoạt động bắt buộc). Mỗi cạnh (s, a, s') có P(s'|s,a) = tần suất trong log
    và reward = -(thời lượng bước trung bình) (paper §4: "average duration ... used to estimate the reward"),
    nên tổng reward của một ca = -LoS. Hành động khả dụng tại s = các hành động đã quan sát tại s trong log.
    Bước lọc biến thể < 10% của paper KHÔNG áp dụng: với log Random hầu như mọi trace là một biến thể riêng.
 2. RL phase: policy iteration với Monte Carlo — Monte Carlo Exploring Starts (Sutton & Barto §5.3, sách paper
    trích), γ = 1 (chú thích 3 của paper); lặp tới khi policy không đổi. (Bản ε-soft đã thử: dao động quanh tối ưu
    ~2.7% và không dừng do nhiễu khám phá -> thay bằng ES, hội tụ chính xác.)
 3. Runtime: tra policy theo state hiện tại (LA lấy từ ngữ cảnh G5); state chưa có trong MDP -> ngẫu nhiên hợp lệ.
"""
import pickle
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from common.baseline_data import Case, done_bits_from_state, profile_from_state

START = -1                     # LA của state ban đầu (chưa làm gì)
GAMMA = 1.0
ROLLOUTS = 1          # chuyển trạng thái trong MDP này tất định -> 1 lần chạy cho return chính xác
MAX_ITERS = 100
STABLE_ITERS = 1

State = Tuple[int, int, int]   # (profile, done_bits, last_activity)


class LogMDP:
    """MDP dựng từ log: cạnh quan sát được, xác suất chuyển theo tần suất, reward = -thời lượng TB."""

    def __init__(self, cases: List[Case], use_last: bool = True):
        """use_last=False: state = (profile, done, START) — MDP bậc 1 không có LA (dùng cho Hundogan)."""
        self.use_last = use_last
        self.count: Dict[Tuple[State, int], Dict[State, int]] = defaultdict(lambda: defaultdict(int))
        dur_sum: Dict[Tuple[State, int], float] = defaultdict(float)
        dur_n: Dict[Tuple[State, int], int] = defaultdict(int)
        self.init_count: Dict[State, int] = defaultdict(int)
        self.terminal = set()
        for c in cases:
            s: State = (c.profile, 0, START)
            self.init_count[s] += 1
            for a, d in zip(c.acts, c.step_durations):
                s2: State = (c.profile, s[1] | (1 << a), a if use_last else START)
                self.count[(s, a)][s2] += 1
                dur_sum[(s, a)] += d
                dur_n[(s, a)] += 1
                s = s2
            self.terminal.add(s)
        self.reward = {k: -dur_sum[k] / dur_n[k] for k in dur_n}
        self.n = dict(dur_n)
        self.actions: Dict[State, List[int]] = defaultdict(list)
        for (s, a) in self.count:
            self.actions[s].append(a)
        for s in self.actions:
            self.actions[s].sort()
        self.init_states = list(self.init_count)
        self.init_p = np.array([self.init_count[s] for s in self.init_states], dtype=float)
        self.init_p /= self.init_p.sum()

    def transition(self, s: State, a: int, rng: np.random.Generator) -> State:
        nxt = self.count[(s, a)]
        keys = list(nxt)
        if len(keys) == 1:
            return keys[0]
        p = np.array([nxt[k] for k in keys], dtype=float)
        return keys[rng.choice(len(keys), p=p / p.sum())]

    def is_terminal(self, s: State) -> bool:
        return not self.actions.get(s)


def mc_policy_iteration(mdp: LogMDP, seed: int = 0, rollouts: int = ROLLOUTS, max_iters: int = MAX_ITERS,
                        stable_iters: int = STABLE_ITERS, gamma: float = GAMMA, verbose: bool = False):
    """Policy iteration với đánh giá Monte Carlo — Monte Carlo Exploring Starts (Sutton & Barto §5.3).

    Mỗi vòng: ĐÁNH GIÁ policy hiện tại từ đầu — với mọi cặp (s, a) của MDP (exploring starts), sinh `rollouts`
    episode bắt đầu bằng (s, a) rồi đi theo π, Q(s,a) = trung bình return; CẢI THIỆN: π(s) = argmax_a Q(s,a).
    Dừng khi π không đổi `stable_iters` vòng liên tiếp. Với MDP hữu hạn, đây là policy iteration nên hội tụ.
    """
    rng = np.random.default_rng(seed)
    policy: Dict[State, int] = {s: acts[int(rng.integers(len(acts)))] for s, acts in mdp.actions.items()}
    history, stable, q = [], 0, {}
    for it in range(1, max_iters + 1):
        q = {}
        for s, acts in mdp.actions.items():                    # Đánh giá Monte Carlo (exploring starts)
            for a in acts:
                tot = 0.0
                for _ in range(rollouts):
                    g, disc = mdp.reward[(s, a)], gamma
                    s2 = mdp.transition(s, a, rng)
                    while not mdp.is_terminal(s2):
                        a2 = policy[s2]
                        g += disc * mdp.reward[(s2, a2)]
                        disc *= gamma
                        s2 = mdp.transition(s2, a2, rng)
                    tot += g
                q[(s, a)] = tot / rollouts
        changed = 0                                             # Cải thiện: greedy theo Q
        for s, acts in mdp.actions.items():
            best = max(acts, key=lambda a: q[(s, a)])
            if q[(s, best)] > q[(s, policy[s])] + 1e-9:          # chỉ đổi khi tốt hơn thật (tránh dao động do hòa)
                policy[s] = best
                changed += 1
        history.append(changed)
        stable = stable + 1 if changed == 0 else 0
        if verbose:
            print(f"  LTA iter {it}: policy changes = {changed}")
        if stable >= stable_iters:
            break
    return policy, q, {"iterations": len(history), "changes_per_iter": history, "converged": stable >= stable_iters}


class LearningToActAgent:
    def __init__(self, state_size: int = 47, action_size: int = 21, seed: int = 0,
                 policy: Optional[Dict[State, int]] = None):
        self.state_size, self.action_size, self.seed = state_size, action_size, seed
        self.policy: Dict[State, int] = policy or {}
        self.info: dict = {}
        self._last = START

    def train(self, cases: List[Case], verbose: bool = True, **kw) -> dict:
        mdp = LogMDP(cases)
        self.policy, _, info = mc_policy_iteration(mdp, seed=self.seed, verbose=verbose, **kw)
        self.info = {"mdp_states": len(mdp.actions) + len(mdp.terminal), "mdp_edges": len(mdp.count), **info}
        if verbose:
            print(f"LearningToAct: MDP {self.info['mdp_states']} states / {self.info['mdp_edges']} edges, "
                  f"{info['iterations']} iterations, converged={info['converged']}")
        return self.info

    # G5: simulator báo lịch sử theo thứ tự -> lấy hoạt động vừa xong (LA)
    def observe_context(self, history, elapsed, now):
        self._last = history[-1] if history else START

    def act(self, state, mask, eps: float = 0.0) -> int:
        valid = np.where(np.asarray(mask) > 0.5)[0]
        if len(valid) == 0:
            return 0
        s = (profile_from_state(state), done_bits_from_state(state), self._last)
        a = self.policy.get(s)
        if a is not None and mask[a] > 0.5:
            return int(a)
        return int(random.choice(list(valid)))

    def save(self, filename: str) -> None:
        with open(filename, "wb") as f:
            pickle.dump({"policy": self.policy, "info": self.info}, f)

    def load(self, filename: str) -> None:
        with open(filename, "rb") as f:
            d = pickle.load(f)
        self.policy, self.info = d["policy"], d["info"]
