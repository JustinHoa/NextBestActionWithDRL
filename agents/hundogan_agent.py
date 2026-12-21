"""Hundogan et al. (2025, Data & Knowledge Engineering) — Q-learning / SARSA trên MDP dựng từ event log.
Cài lại theo paper gốc (BASELINE_AUDIT, quyết định 2026-11-30).

Theo paper:
 - §4.1 Algorithm 1 (MDP bậc 1): state = nhãn của sự kiện, P(s,a,s') = freq(s,a,s')/freq(s,a) (Eq.1),
   reward theo tri thức miền. Chuyển thể: state = (nhóm bệnh nhân, tập hoạt động đã làm) (cần để biết hoạt động
   nào còn lại), reward = -thời lượng bước trung bình của cạnh (tổng = -LoS). Hành động khả dụng = hành động đã
   quan sát tại state trong log. Dùng chung LogMDP với LearningToAct (use_last=False).
 - §5.4: agent học ONLINE trong MDP đã dựng, ε-greedy, 10.000 episode mỗi lần chạy.
   Tinh chỉnh tuần tự: γ ∈ {0.2,...,1.0} (α=ε=0.1) -> ε ∈ {0.1,...,0.5} (γ tốt nhất, α=0.1) -> α ∈ {0.1,...,0.5}.
   Sau đó huấn luyện 3 agent cùng tham số, chọn agent tốt nhất qua validation.
   Chuyển thể (đã chốt): tiêu chí chọn = LoS trung bình trên các ngày VALIDATION của simulator (không phải ngày test).
 - Không cài biến thể SMDP (§4.2, §6.4) -> sửa câu "over SMDP" trong paper của mình (D16).
"""
import pickle
import random
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from agents.learning_to_act_agent import START, LogMDP
from common.baseline_data import Case, done_bits_from_state, profile_from_state

EPISODES = 10_000
GRID = [0.2, 0.4, 0.6, 0.8, 1.0]       # γ
EPS_GRID = [0.1, 0.2, 0.3, 0.4, 0.5]
ALPHA_GRID = [0.1, 0.2, 0.3, 0.4, 0.5]
N_CANDIDATES = 3


def train_tabular(mdp: LogMDP, algo: str, alpha: float, gamma: float, eps: float,
                  episodes: int = EPISODES, seed: int = 0) -> Dict[Tuple, np.ndarray]:
    """Huấn luyện Q-learning ('QL') hoặc SARSA ('SARSA') online trong MDP. Q chỉ định nghĩa trên hành động khả dụng."""
    rng = np.random.default_rng(seed)
    q: Dict[Tuple, Dict[int, float]] = {s: {a: 0.0 for a in acts} for s, acts in mdp.actions.items()}

    def choose(s):
        acts = mdp.actions[s]
        if rng.random() < eps:
            return acts[int(rng.integers(len(acts)))]
        qs = q[s]
        best = max(qs.values())
        ties = [a for a in acts if qs[a] == best]
        return ties[int(rng.integers(len(ties)))]

    for _ in range(episodes):
        s = mdp.init_states[rng.choice(len(mdp.init_states), p=mdp.init_p)]
        a = choose(s)
        while True:
            r = mdp.reward[(s, a)]
            s2 = mdp.transition(s, a, rng)
            if mdp.is_terminal(s2):
                q[s][a] += alpha * (r - q[s][a])
                break
            a2 = choose(s2)
            nxt = max(q[s2].values()) if algo == "QL" else q[s2][a2]
            q[s][a] += alpha * (r + gamma * nxt - q[s][a])
            s, a = s2, a2
    return q


class HundoganAgent:
    def __init__(self, state_size: int = 47, action_size: int = 21, seed: int = 0, algo: str = "QL",
                 alpha: float = 0.2, gamma: float = 0.2, eps: float = 0.1):
        assert algo in ("QL", "SARSA")
        self.state_size, self.action_size, self.seed, self.algo = state_size, action_size, seed, algo
        self.alpha, self.gamma, self.eps = alpha, gamma, eps
        self.q: Dict[Tuple, Dict[int, float]] = {}
        self.info: dict = {}

    def fit(self, mdp: LogMDP, episodes: int = EPISODES, seed: Optional[int] = None) -> "HundoganAgent":
        self.q = train_tabular(mdp, self.algo, self.alpha, self.gamma, self.eps, episodes,
                               self.seed if seed is None else seed)
        return self

    def act(self, state, mask, eps: float = 0.0) -> int:
        valid = np.where(np.asarray(mask) > 0.5)[0]
        if len(valid) == 0:
            return 0
        qs = self.q.get((profile_from_state(state), done_bits_from_state(state), START))
        cand = [a for a in valid if qs is not None and a in qs]
        if not cand:
            return int(random.choice(list(valid)))
        best = max(qs[a] for a in cand)
        return int(random.choice([a for a in cand if qs[a] == best]))

    def save(self, filename: str) -> None:
        with open(filename, "wb") as f:
            pickle.dump({"q": self.q, "algo": self.algo, "alpha": self.alpha, "gamma": self.gamma,
                         "eps": self.eps, "info": self.info}, f)

    def load(self, filename: str) -> None:
        with open(filename, "rb") as f:
            d = pickle.load(f)
        self.q, self.algo, self.info = d["q"], d["algo"], d["info"]
        self.alpha, self.gamma, self.eps = d["alpha"], d["gamma"], d["eps"]


def tune_and_train(cases: List[Case], algo: str, validate: Callable[[HundoganAgent], float], seed: int = 0,
                   episodes: int = EPISODES, n_candidates: int = N_CANDIDATES, verbose: bool = True):
    """Quy trình §5.4: tinh chỉnh tuần tự γ -> ε -> α (tiêu chí: validate(agent) = LoS validation, càng nhỏ càng tốt),
    rồi huấn luyện n_candidates agent cùng tham số, trả về agent tốt nhất trên validation + nhật ký."""
    mdp = LogMDP(cases, use_last=False)
    log = []

    def score(alpha, gamma, eps, s):
        ag = HundoganAgent(algo=algo, alpha=alpha, gamma=gamma, eps=eps, seed=s).fit(mdp, episodes)
        v = float(validate(ag))
        log.append({"alpha": alpha, "gamma": gamma, "eps": eps, "seed": s, "val_los": v})
        if verbose:
            print(f"  {algo} α={alpha} γ={gamma} ε={eps} seed={s}: val LoS {v:.2f}")
        return v, ag

    gamma = min(GRID, key=lambda g: score(0.1, g, 0.1, seed)[0])
    eps = min(EPS_GRID, key=lambda e: score(0.1, gamma, e, seed)[0])
    alpha = min(ALPHA_GRID, key=lambda a: score(a, gamma, eps, seed)[0])
    cands = [score(alpha, gamma, eps, seed + 1000 + k) for k in range(n_candidates)]
    best_v, best = min(cands, key=lambda t: t[0])
    best.info = {"alpha": alpha, "gamma": gamma, "eps": eps, "best_val_los": best_v, "episodes": episodes,
                 "mdp_states": len(mdp.actions) + len(mdp.terminal), "tuning_log": log}
    return best
