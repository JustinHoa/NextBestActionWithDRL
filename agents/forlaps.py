"""FORLAPS (Abbasi et al., arXiv:2501.10543 v2) — cài đặt lại theo paper gốc (BASELINE_AUDIT, quyết định 2026-11-30).

5 bước của FORLAPS, chuyển thể cho quy trình khám sức khỏe:
 1. Dataset: event log Random 20 ngày (seed riêng, common/baseline_data). Kết cục liên tục = LoS;
    kết cục XẤU (vi phạm KPI) = LoS > Q3 LoS của log huấn luyện.
 2. Offline RL: Q-learning dạng bảng (Algorithm 1, Eq.1). State = (nhóm bệnh nhân, tập hoạt động đã làm) —
    tương đương "remaining tasks" (Table 3 bản v1). Reward định hình theo độ dài (Eq.2 v2):
      ca tốt: +R_GOOD mỗi bước; ca xấu: -R_BAD * |s_t| (|s_t| = số hoạt động đã làm trước bước này).
    Hằng số lấy theo code gốc của tác giả (github.com/mstabc/FORLAPS): R_GOOD = 0.3, R_BAD = 0.01, α = 0.2, γ = 0.8.
 3. Data augmentation theo quy trình (§2.3 v2): N_COPIES = 50 bản sao; mỗi bản: nhiễu timestamp
    t_j' = t_j + ε·Δt_ij, ε ~ U[-0.1, 0.1] (làm đổi thứ tự hoạt động); xoá ngẫu nhiên 5% ca hoàn chỉnh;
    KHÔNG xoá hoạt động (mọi hoạt động đều thiết yếu — paper: "excluding those known to be essential");
    lọc theo luật nghiệp vụ B (Eq.4) = luật thứ tự/đối tượng của quy trình (rule_mask): trace vi phạm bị loại.
 4. Fine-tuned RL: tiếp tục Q-learning TỪ bảng Q đã huấn luyện ở bước 2, trên dữ liệu tăng cường.
 5. Validation: chạy policy trong simulator (pipeline đánh giá chung).
Khi triển khai: argmax Q trên hành động hợp lệ; hòa (kể cả state chưa gặp, Q = 0) -> chọn ngẫu nhiên trong các hành
động hòa (không thiên về thứ tự chỉ số).
"""
import os
import pickle
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from common.baseline_data import (Case, done_bits_from_state, profile_from_state, valid_actions)

R_GOOD = 0.3
R_BAD = 0.01
ALPHA = 0.2
GAMMA = 0.8
N_COPIES = 50
NOISE = 0.10
DROP_CASE_FRAC = 0.05
KPI_QUANTILE = 0.75

Trace = Tuple[int, List[int], bool]   # (profile, acts theo thứ tự, ca xấu?)


def trace_is_valid(profile: int, acts: List[int]) -> bool:
    """Luật nghiệp vụ B (Eq.4): mọi hoạt động phải hợp lệ tại thời điểm thực hiện."""
    done = 0
    for a in acts:
        if a not in valid_actions(profile, done):
            return False
        done |= 1 << a
    return True


def augment_cases(cases: List[Case], rng: np.random.Generator, n_copies: int = N_COPIES,
                  noise: float = NOISE, drop_frac: float = DROP_CASE_FRAC, threshold: float = None):
    """Bước 3: trả về (danh sách trace tăng cường, thống kê). Nhãn kết cục giữ theo ca gốc."""
    out: List[Trace] = []
    stats = {"copies": n_copies, "dropped_cases": 0, "reordered": 0, "rejected_by_rules": 0, "kept": 0}
    for _ in range(n_copies):
        drop = rng.random(len(cases)) < drop_frac
        for c, dr in zip(cases, drop):
            if dr:
                stats["dropped_cases"] += 1
                continue
            t = np.cumsum(c.step_durations) + c.arrival          # thời điểm COMPLETE
            prev = np.concatenate(([c.arrival], t[:-1]))
            eps = rng.uniform(-noise, noise, size=len(t))
            t_new = t + eps * (t - prev)                          # Eq.3: t_j + ε·Δt_ij
            order = np.argsort(t_new, kind="stable")
            acts = [c.acts[i] for i in order]
            if acts != c.acts:
                stats["reordered"] += 1
            if not trace_is_valid(c.profile, acts):
                stats["rejected_by_rules"] += 1
                continue
            out.append((c.profile, acts, c.los > threshold))
            stats["kept"] += 1
    return out, stats


class ForlapsAgent:
    def __init__(self, state_size: int = 47, action_size: int = 21, seed: int = 0,
                 alpha: float = ALPHA, gamma: float = GAMMA):
        self.state_size, self.action_size, self.seed = state_size, action_size, seed
        self.alpha, self.gamma = alpha, gamma
        self.q: Dict[Tuple[int, int], np.ndarray] = {}
        self.threshold: Optional[float] = None
        self.info: dict = {}

    # ---------------------------------------------------------------- learning
    def _qrow(self, key):
        row = self.q.get(key)
        if row is None:
            row = self.q[key] = np.zeros(self.action_size, dtype=np.float64)
        return row

    def _learn_trace(self, profile: int, acts: List[int], bad: bool) -> None:
        done = 0
        n = len(acts)
        for t, a in enumerate(acts):
            r = -R_BAD * t if bad else R_GOOD                  # Eq.2: -r·|s_t| khi vi phạm KPI
            nxt = done | (1 << a)
            if t == n - 1:
                target = r
            else:
                valid = list(valid_actions(profile, nxt))
                target = r + self.gamma * float(self._qrow((profile, nxt))[valid].max())
            row = self._qrow((profile, done))
            row[a] += self.alpha * (target - row[a])            # Eq.1
            done = nxt

    def train(self, cases: List[Case], n_copies: int = N_COPIES, verbose: bool = True) -> dict:
        rng = np.random.default_rng(self.seed)
        self.threshold = float(np.quantile([c.los for c in cases], KPI_QUANTILE))
        original: List[Trace] = [(c.profile, list(c.acts), c.los > self.threshold) for c in cases]
        # Bước 2: offline Q-learning trên log gốc
        for i in rng.permutation(len(original)):
            self._learn_trace(*original[i])
        n_pre = len(self.q)
        # Bước 3 + 4: tăng cường rồi fine-tune từ bảng Q đã có
        aug, stats = augment_cases(cases, rng, n_copies=n_copies, threshold=self.threshold)
        for i in rng.permutation(len(aug)):
            self._learn_trace(*aug[i])
        self.info = {"threshold_los": self.threshold, "n_cases": len(cases),
                     "bad_frac": float(np.mean([b for _, _, b in original])),
                     "states_after_pretrain": n_pre, "states_after_finetune": len(self.q), **stats}
        if verbose:
            print(f"FORLAPS: Q3 LoS={self.threshold:.1f} | states {n_pre} -> {len(self.q)} | "
                  f"augmented kept {stats['kept']} (reordered {stats['reordered']}, "
                  f"rejected {stats['rejected_by_rules']}, dropped {stats['dropped_cases']})")
        return self.info

    # ---------------------------------------------------------------- acting
    def act(self, state, mask, eps: float = 0.0) -> int:
        valid = np.where(np.asarray(mask) > 0.5)[0]
        if len(valid) == 0:
            return 0
        row = self.q.get((profile_from_state(state), done_bits_from_state(state)))
        if row is None:
            return int(random.choice(list(valid)))
        vals = row[valid]
        best = valid[np.isclose(vals, vals.max())]
        return int(random.choice(list(best)))

    def save(self, filename: str) -> None:
        with open(filename, "wb") as f:
            pickle.dump({"q": self.q, "threshold": self.threshold, "info": self.info,
                         "alpha": self.alpha, "gamma": self.gamma}, f)

    def load(self, filename: str) -> None:
        with open(filename, "rb") as f:
            d = pickle.load(f)
        self.q, self.threshold, self.info = d["q"], d["threshold"], d["info"]
        self.alpha, self.gamma = d["alpha"], d["gamma"]


def run_forlaps_once(train_seed: int = 123, eval_seed: int = 42, num_patients: int = 200, log_dir: str = None):
    """Điểm vào cũ của main_1 (giữ chữ ký). Đánh giá chính thức sẽ chạy qua pipeline (validation/test seed)."""
    from common.baseline_data import load_baseline_cases
    from common.registry import simulate_day
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    log_dir = log_dir or os.path.join(root, "logs", "FORLAPS")
    os.makedirs(log_dir, exist_ok=True)
    cases = load_baseline_cases(os.path.join(root, "data", "baseline_logs", f"N{num_patients}"),
                                num_patients=num_patients)
    agent = ForlapsAgent(seed=train_seed)
    agent.train(cases)
    agent.save(os.path.join(log_dir, f"model_{num_patients}.pkl"))
    base = simulate_day("unlimited", None, eval_seed, num_patients)["avg_time"]
    avg = simulate_day("unlimited", agent, eval_seed, num_patients)["avg_time"]
    print(f"FORLAPS Avg Time: {avg:.2f} | Random: {base:.2f}")
    return agent.info, base, avg
