"""Môi trường process mining kiểu gym của Soliman et al. (2025) — cài lại theo paper (BASELINE_AUDIT §B, §D).

Paper (§3–4): môi trường dựng từ event log; chuyển trạng thái "hợp lệ" = có cạnh trực tiếp trong log,
"không hợp lệ" = không có trong log (Table 5); xác suất chuyển = số cạnh ra tới đích / tổng cạnh ra (§3.5).
Episode kết thúc khi tới đích ('end'). Hành động không hợp lệ bị PHẠT (không mask) và trạng thái giữ nguyên.

Chuyển thể cho quy trình khám (phải làm đủ mọi hoạt động bắt buộc):
 - state = (nhóm bệnh nhân, tập hoạt động đã làm); vector cho mạng = [giới tính, hôn nhân, bitmask 21] (23 chiều),
   nam luôn mã hôn nhân = 0 (hôn nhân không ảnh hưởng quy trình của nam).
 - "tới đích" = hoàn thành hoạt động bắt buộc cuối cùng.
 - Không có trạng thái hấp thụ (nút cổ chai) vì quy trình không có trạng thái nào như vậy.
 - Trạng thái ban đầu: tập rỗng, nhóm bệnh nhân lấy theo phân bố trong log.
 - Giới hạn MAX_STEPS bước/episode để episode không kéo dài vô hạn khi agent liên tục chọn hành động không hợp lệ
   (paper không nêu).
Reward:
  QL  (Table 5/6): không hợp lệ -1, hợp lệ = xác suất chuyển, tới đích +10.
  DQN (Table 7/8): không hợp lệ -10, hợp lệ nhưng không phải xác suất cao nhất -10, hợp lệ có xác suất cao nhất +0.1,
                   tới đích +100.
"""
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from common.baseline_data import PROFILE_FEMALE_MARRIED, PROFILE_MALE, Case, required_bits

MAX_STEPS = 100
REWARDS = {
    "QL": {"invalid": -1.0, "terminal": 10.0},
    "DQN": {"invalid": -10.0, "other": -10.0, "best": 0.1, "terminal": 100.0},
}


def transition_probs(cases: List[Case]) -> Dict[Tuple[int, int], Dict[int, float]]:
    """P(a | state) từ log: số lần đi a từ state / tổng số lần rời state (§3.5)."""
    cnt: Dict[Tuple[int, int], Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for c in cases:
        done = 0
        for a in c.acts:
            cnt[(c.profile, done)][a] += 1
            done |= 1 << a
    return {k: {a: n / sum(v.values()) for a, n in v.items()} for k, v in cnt.items()}


def encode(profile: int, done: int) -> np.ndarray:
    v = np.zeros(23, dtype=np.float32)
    v[0] = 1.0 if profile == PROFILE_MALE else 0.0
    v[1] = 1.0 if profile == PROFILE_FEMALE_MARRIED else 0.0
    for i in range(21):
        v[2 + i] = done >> i & 1
    return v


class SolimanEnv:
    def __init__(self, cases: List[Case], scheme: str, seed: int = 0, max_steps: int = MAX_STEPS):
        assert scheme in REWARDS
        self.scheme, self.max_steps = scheme, max_steps
        self.probs = transition_probs(cases)
        prof = np.array([c.profile for c in cases])
        self.profiles = np.array(sorted(set(prof.tolist())))
        self.profile_p = np.array([np.mean(prof == p) for p in self.profiles])
        self.rng = np.random.default_rng(seed)
        self.action_size = 21

    def reset(self) -> np.ndarray:
        self.profile = int(self.rng.choice(self.profiles, p=self.profile_p))
        self.done_bits, self.steps = 0, 0
        return encode(self.profile, self.done_bits)

    def key(self):
        return (self.profile, self.done_bits)

    def step(self, a: int):
        """Trả về (state, reward, done, info). info['valid'] = chuyển trạng thái có trong log."""
        rw = REWARDS[self.scheme]
        self.steps += 1
        probs = self.probs.get(self.key(), {})
        if a not in probs:                                   # không có cạnh trong log -> phạt, đứng yên
            done = self.steps >= self.max_steps
            return encode(self.profile, self.done_bits), rw["invalid"], done, {"valid": False, "truncated": done}
        p = probs[a]
        is_best = p == max(probs.values())
        self.done_bits |= 1 << a
        if self.done_bits == required_bits(self.profile):    # tới đích
            return encode(self.profile, self.done_bits), rw["terminal"], True, {"valid": True, "truncated": False}
        if self.scheme == "QL":
            r = p
        else:
            r = rw["best"] if is_best else rw["other"]
        done = self.steps >= self.max_steps
        return encode(self.profile, self.done_bits), r, done, {"valid": True, "truncated": done}
