"""Weinzierl et al. (2020) — Prescriptive BPM: Recommending Next Best Actions. Cài lại theo paper gốc
(BASELINE_AUDIT §B, §D; sửa lỗi N1, N2 của bản cũ).

Offline (§3.1):
 - mpp: LSTM đa nhiệm theo Tax et al. — lớp LSTM chung -> 2 nhánh, mỗi nhánh 1 lớp LSTM + lớp ra:
   nhánh hoạt động kế tiếp (softmax, có token END) và nhánh KPI của hoạt động kế tiếp (hồi quy).
   Đầu vào: one-hot hoạt động của tiền tố (Eq.2–3). Huấn luyện: Nadam, batch 256, cross-entropy + MSE (§4.3),
   dừng sớm theo tập kiểm định nội bộ (20% ca, patience 10) như Tax et al.
   KPI = thời gian (throughput time); KPI của một sự kiện = thời lượng bước (G3: COMPLETE -> COMPLETE).
 - mcs: k láng giềng gần nhất (tìm chính xác, cùng kết quả với ball tree) trên hậu tố gồm CẢ hoạt động và KPI
   ("semantic similarity between the suffixes of activities and KPI values", §4.3).
Online (§3.2):
 1. Tiền tố = các hoạt động đã làm THEO THỨ TỰ THẬT (ngữ cảnh G5) — sửa N1 (bản cũ sắp xếp theo chỉ số).
 2. Dự đoán hậu tố lặp bằng mpp. Không dự đoán hậu tố khi tiền tố ≤ 1 (theo Tax/paper).
 3. KPI tổng = thời gian đã trôi qua thật (ngữ cảnh G5) + KPI hậu tố dự đoán — sửa N2 (bản cũ dùng thời gian phục vụ TB).
    Ngưỡng t = thời gian thông qua trung bình của log huấn luyện (§4.3).
 4. Nếu vượt t: lấy k hậu tố gần nhất, sắp theo tổng KPI tăng dần, chọn ứng viên đầu tiên VƯỢT QUA mô phỏng quy trình
    (BPS): toàn bộ hậu tố phải thực hiện được từ trạng thái hiện tại theo luật quy trình và hoàn thành đúng các hoạt động
    còn lại. Hành động = hoạt động đầu của ứng viên đó. Nếu không ứng viên nào đạt -> hoạt động dự đoán kế tiếp (§3.2).
 5. Không vượt t -> hoạt động kế tiếp khả năng cao nhất (giới hạn trong hoạt động hợp lệ).
 k ∈ {5, 10, 15} (§4.3) chọn trên ngày VALIDATION.
"""
import pickle
import random
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from common.baseline_data import Case, done_bits_from_state, profile_from_state, required_bits, valid_actions

N_ACT = 21
END = 21
K_GRID = (5, 10, 15)


class MultiTaskLSTM(nn.Module):
    """Kiến trúc Tax et al. (2017): LSTM chung + 2 nhánh LSTM (hoạt động / KPI)."""

    def __init__(self, hidden: int = 100):
        super().__init__()
        self.shared = nn.LSTM(N_ACT + 1, hidden, batch_first=True)
        self.act_lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.kpi_lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.act_out = nn.Linear(hidden, N_ACT + 1)
        self.kpi_out = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        h, _ = self.shared(x)
        ha, _ = self.act_lstm(h)
        hk, _ = self.kpi_lstm(h)
        idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, ha.size(2))
        return self.act_out(ha.gather(1, idx).squeeze(1)), self.kpi_out(hk.gather(1, idx).squeeze(1)).squeeze(1)


def _onehot(prefixes: List[List[int]], max_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    x = np.zeros((len(prefixes), max_len, N_ACT + 1), dtype=np.float32)
    for i, p in enumerate(prefixes):
        for j, a in enumerate(p[-max_len:]):
            x[i, j, a] = 1.0
    return torch.as_tensor(x), torch.as_tensor([min(len(p), max_len) for p in prefixes], dtype=torch.long)


class NextBestActionAgent:
    def __init__(self, state_size: int = 47, action_size: int = 21, seed: int = 0, k_neighbors: int = 10,
                 hidden: int = 100, max_epochs: int = 100, patience: int = 10, batch_size: int = 256):
        self.seed, self.k = seed, k_neighbors
        self.hidden, self.max_epochs, self.patience, self.batch_size = hidden, max_epochs, patience, batch_size
        self.mpp: Optional[MultiTaskLSTM] = None
        self.threshold: Optional[float] = None
        self.info: dict = {}
        self.stats = {"decisions": 0, "prescriptive": 0, "candidate_used": 0, "fallback_random": 0}
        self._hist: List[int] = []
        self._elapsed = 0.0

    # ------------------------------------------------------------------ offline
    def train(self, cases: List[Case], verbose: bool = True) -> dict:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.threshold = float(np.mean([c.los for c in cases]))           # t = thời gian thông qua TB
        steps = np.concatenate([c.step_durations for c in cases])
        self.kpi_mean, self.kpi_std = float(steps.mean()), float(steps.std() or 1.0)
        self.max_len = max(len(c.acts) for c in cases)
        order = rng.permutation(len(cases))
        n_val = max(1, len(cases) // 5)
        tr = [cases[i] for i in order[n_val:]]
        va = [cases[i] for i in order[:n_val]]
        Xtr, Xva = self._samples(tr), self._samples(va)
        self.mpp = MultiTaskLSTM(self.hidden)
        opt = torch.optim.NAdam(self.mpp.parameters(), lr=0.002)          # Nadam (Keras mặc định lr=0.002)
        ce, mse = nn.CrossEntropyLoss(), nn.MSELoss()
        best, best_state, bad, hist = np.inf, None, 0, []
        for ep in range(self.max_epochs):
            self.mpp.train()
            perm = rng.permutation(len(Xtr[0]))
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                la, lk = self.mpp(Xtr[0][b], Xtr[1][b])
                loss = ce(la, Xtr[2][b]) + mse(lk, Xtr[3][b])
                opt.zero_grad(); loss.backward(); opt.step()
            self.mpp.eval()
            with torch.no_grad():
                la, lk = self.mpp(Xva[0], Xva[1])
                v = float(ce(la, Xva[2]) + mse(lk, Xva[3]))
            hist.append(v)
            if v < best - 1e-5:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in self.mpp.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.mpp.load_state_dict(best_state)
        self.mpp.eval()
        self._build_suffix_db(cases)
        with torch.no_grad():
            la, _ = self.mpp(Xva[0], Xva[1])
            acc = float((la.argmax(1) == Xva[2]).float().mean())
        self.info = {"threshold": self.threshold, "epochs": len(hist), "best_val_loss": best,
                     "next_activity_acc_val": acc, "n_suffixes": len(self.db_first)}
        if verbose:
            print(f"NBA: epochs {len(hist)} | val loss {best:.4f} | next-act acc {acc:.3f} | "
                  f"t = {self.threshold:.1f} | {len(self.db_first)} suffixes")
        return self.info

    def _samples(self, cases: List[Case]):
        pre, ya, yk = [], [], []
        for c in cases:
            acts = c.acts + [END]
            kpis = list(c.step_durations) + [0.0]
            for k in range(1, len(acts)):
                pre.append(acts[:k]); ya.append(acts[k]); yk.append((kpis[k] - self.kpi_mean) / self.kpi_std)
        x, ln = _onehot(pre, self.max_len)
        return x, ln, torch.as_tensor(ya, dtype=torch.long), torch.as_tensor(yk, dtype=torch.float32)

    def _suffix_vec(self, acts: List[int], kpis: List[float]) -> np.ndarray:
        """Vector hậu tố (hoạt động, KPI) cho kNN: [ordinal 1..21 | KPI chuẩn hoá theo TB bước], đệm 0."""
        v = np.zeros(2 * self.max_len, dtype=np.float32)
        for i, (a, k) in enumerate(zip(acts[:self.max_len], kpis[:self.max_len])):
            v[2 * i] = a + 1
            v[2 * i + 1] = k / self.kpi_mean
        return v

    def _build_suffix_db(self, cases: List[Case]):
        acts_l, kpi_tot, vecs = [], [], []
        for c in cases:
            for k in range(1, len(c.acts)):
                s, d = c.acts[k:], c.step_durations[k:]
                acts_l.append(tuple(s)); kpi_tot.append(float(sum(d))); vecs.append(self._suffix_vec(s, d))
        self.db_acts, self.db_kpi, self.db_vec = acts_l, np.array(kpi_tot), np.stack(vecs)
        self.db_first = [s[0] for s in acts_l]

    # ------------------------------------------------------------------ online
    def observe_context(self, history, elapsed, now):
        self._hist, self._elapsed = list(history), float(elapsed)

    def _predict_next(self, prefix: List[int]) -> Tuple[np.ndarray, float]:
        x, ln = _onehot([prefix], self.max_len)
        with torch.no_grad():
            la, lk = self.mpp(x, ln)
        return torch.softmax(la[0], 0).numpy(), float(lk[0]) * self.kpi_std + self.kpi_mean

    def _predict_suffix(self, prefix: List[int]):
        acts, kpis, cur = [], [], list(prefix)
        for _ in range(N_ACT):
            p, k = self._predict_next(cur)
            a = int(np.argmax(p))
            if a == END or a in cur:
                break
            acts.append(a); kpis.append(max(0.0, k)); cur.append(a)
        return acts, kpis

    @staticmethod
    def _conforms(profile: int, done: int, suffix) -> bool:
        """Mô phỏng quy trình (BPS): hậu tố thực hiện được từ trạng thái hiện tại và hoàn thành đúng phần còn lại."""
        for a in suffix:
            if a not in valid_actions(profile, done):
                return False
            done |= 1 << a
        return done == required_bits(profile)

    def act(self, state, mask, eps: float = 0.0) -> int:
        valid = np.where(np.asarray(mask) > 0.5)[0]
        if len(valid) == 0:
            return 0
        self.stats["decisions"] += 1
        profile, done = profile_from_state(state), done_bits_from_state(state)
        prefix = self._hist if self._hist else []
        p_next, _ = self._predict_next(prefix if prefix else [0])
        most_likely = int(valid[np.argmax(p_next[valid])])               # hoạt động kế tiếp khả năng cao nhất (hợp lệ)
        if len(prefix) <= 1:
            return most_likely
        suf_a, suf_k = self._predict_suffix(prefix)
        if self._elapsed + sum(suf_k) > self.threshold and suf_a:     # cần can thiệp
            self.stats["prescriptive"] += 1
            q = self._suffix_vec(suf_a, suf_k)
            k = min(self.k, len(self.db_first))
            nn_idx = np.argpartition(np.linalg.norm(self.db_vec - q, axis=1), k - 1)[:k]
            for i in sorted(nn_idx, key=lambda i: self.db_kpi[i]):
                if self._conforms(profile, done, self.db_acts[i]):
                    self.stats["candidate_used"] += 1
                    return int(self.db_first[i])
            a = int(np.argmax(p_next))                                  # không ứng viên nào đạt: hoạt động dự đoán
            if a < N_ACT and mask[a] > 0.5:
                return a
            self.stats["fallback_random"] += 1
            return int(random.choice(list(valid)))
        return most_likely

    def save(self, filename: str) -> None:
        with open(filename, "wb") as f:
            pickle.dump({k: v for k, v in self.__dict__.items() if k not in ("mpp",)} |
                        {"mpp_state": self.mpp.state_dict()}, f)

    def load(self, filename: str) -> None:
        with open(filename, "rb") as f:
            d = pickle.load(f)
        st = d.pop("mpp_state")
        self.__dict__.update(d)
        self.mpp = MultiTaskLSTM(self.hidden)
        self.mpp.load_state_dict(st)
        self.mpp.eval()


def train_nba(cases: List[Case], validate, seed: int = 0, verbose: bool = True, **kw) -> NextBestActionAgent:
    """Huấn luyện mpp + mcs một lần, chọn k ∈ {5, 10, 15} theo LoS validation."""
    ag = NextBestActionAgent(seed=seed, **kw)
    ag.train(cases, verbose=verbose)
    res = {}
    for k in K_GRID:
        ag.k = k
        res[k] = float(validate(ag))
        if verbose:
            print(f"  NBA k={k}: val LoS {res[k]:.2f}")
    ag.k = min(res, key=res.get)
    ag.info = {**ag.info, "k": ag.k, "val_by_k": res, "best_val_los": res[ag.k]}
    return ag
