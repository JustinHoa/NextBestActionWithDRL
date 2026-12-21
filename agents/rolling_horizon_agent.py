"""Rolling-horizon optimisation baseline (REVISION_NOTES D18, reviewer R1-1).

Tại MỖI quyết định, giải TỐI ƯU CHÍNH XÁC bài toán sắp thứ tự các hoạt động còn lại của bệnh nhân hiện tại
trên một mô hình tất định dựng từ ảnh chụp hệ thống lúc đó, thực hiện hoạt động đầu tiên của lời giải, rồi
giải lại ở quyết định sau (re-optimisation / model predictive control).

Mô hình (ảnh chụp tại thời điểm t0, đọc từ chính state mà các agent khác nhận):
  * w_a   = thời gian chờ ước lượng ở hoạt động a = hàng đợi · thời gian phục vụ TB / số nhân viên
            (state[23:44]·200; giống Greedy của môi trường, kể cả quy ước ưu tiên của ca cấp cứu).
            T_a = t0 + w_a là lúc hàng đợi hiện tại ở a được giải phóng (hàng chỉ "rút", không tính người đến mới).
  * m_a   = thời gian phục vụ trung bình (activity_info.json; Payment = TB Cash/Credit).
  * Vào a lúc s -> xong lúc max(s, T_a) + m_a.
  * Xét nghiệm máu / nước tiểu xong lúc f -> có kết quả lúc f + 60 / f + 45; Conclusion chỉ bắt đầu khi có đủ kết quả
    (kết quả của mẫu đã lấy đọc từ 2 chiều lab của state).
  * Thứ tự hợp lệ theo luật quy trình (`common.baseline_data.valid_actions`); hành động đầu tiên còn bị giới hạn
    bởi mask thật (vd. giới hạn sức chứa ở môi trường hàng đợi).
Mục tiêu: thời điểm hoàn thành hoạt động cuối cùng (= LoS còn lại) nhỏ nhất.
Lời giải: quy hoạch động trên tập đã-làm với nhãn Pareto (thời điểm hiện tại, thời điểm có đủ kết quả XN) —
CHÍNH XÁC (bằng vét cạn mọi thứ tự, xem tests/revision/test_rolling_horizon.py). Hòa -> hành động có w_a nhỏ hơn,
rồi chỉ số nhỏ hơn.
"""
import json
import os
import pickle

import numpy as np

from common.baseline_data import done_bits_from_state, profile_from_state, required_bits, valid_actions
from common.env_common import BLOOD_TEST_IDX, CONCLUSION_IDX, LAB_NORM, LAB_RESULT_DELAYS, URINE_TEST_IDX

WAIT_SCALE = 200.0   # norm_wait = raw_wait / 200 trong mọi simulator / env


def _mean_service_times():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw", "activity_info.json")
    with open(path, "r", encoding="utf-8") as f:
        info = json.load(f)
    out = np.zeros(21)
    for name, v in info.items():
        m = v["mean_time"]
        out[int(v["id"]) - 1] = (m["Cash"] + m["Credit"]) / 2 if isinstance(m, dict) else m
    return out


MEAN_SERVICE = _mean_service_times()


def _pareto_insert(labels, t, lab, first):
    """labels: list[(t, lab, first)]; giữ các nhãn không bị trội (t nhỏ hơn VÀ lab nhỏ hơn)."""
    for (t2, l2, _) in labels:
        if t2 <= t and l2 <= lab:
            return labels
    kept = [x for x in labels if not (t <= x[0] and lab <= x[1])]
    kept.append((t, lab, first))
    return kept


def plan(profile, done, release, service, lab_ready, first_allowed=None, t0=0.0):
    """Tối ưu chính xác. release[a] = T_a (tuyệt đối), lab_ready = thời điểm có đủ kết quả của mẫu ĐÃ lấy.
    Trả về (thời điểm hoàn thành nhỏ nhất, {hành động đầu: thời điểm hoàn thành tốt nhất bắt đầu bằng nó})."""
    goal = required_bits(profile)

    def step(a, t, lab):
        s = max(t, lab) if a == CONCLUSION_IDX else t
        fin = max(s, release[a]) + service[a]
        return fin, (max(lab, fin + LAB_RESULT_DELAYS[a]) if a in LAB_RESULT_DELAYS else lab)

    def finish(d0, t, lab):
        """Hoàn thành sớm nhất từ (d0, t, lab): DP theo lớp, nhãn Pareto (t, lab) — chính xác vì max(·)+c đơn điệu."""
        layer = {d0: [(t, lab, None)]}
        best = np.inf
        while layer:
            nxt = {}
            for d, labels in layer.items():
                if d == goal:
                    best = min(best, min(x[0] for x in labels))
                    continue
                for a in valid_actions(profile, d):
                    d2 = d | (1 << a)
                    for (tt, ll, _) in labels:
                        f2, l2 = step(a, tt, ll)
                        nxt[d2] = _pareto_insert(nxt.get(d2, []), f2, l2, None)
            layer = nxt
        return best

    best_by_first = {}
    if done == goal:
        return t0, best_by_first
    for a in valid_actions(profile, done):
        if first_allowed is not None and a not in first_allowed:
            continue
        f, l2 = step(a, t0, lab_ready)
        best_by_first[a] = finish(done | (1 << a), f, l2)
    best = min(best_by_first.values()) if best_by_first else np.inf
    return best, best_by_first


class RollingHorizonAgent:
    """`greedy` = Greedy của môi trường (dùng để đọc thời gian chờ ước lượng từ state đúng quy ước môi trường đó)."""

    def __init__(self, greedy, state_size=None, action_size=21):
        self.greedy = greedy
        self.state_size = state_size if state_size is not None else greedy.state_size
        self.action_size = action_size
        self.n_solves = 0

    def act(self, state, mask, eps: float = 0.0) -> int:
        state = np.asarray(state, dtype=float)
        mask = np.asarray(mask, dtype=np.float32)
        allowed = [int(a) for a in np.where(mask > 0.5)[0]]
        if len(allowed) <= 1:
            return allowed[0] if allowed else 0
        wait = np.asarray(self.greedy._extract_waiting_times(state), dtype=float) * WAIT_SCALE
        profile, done = profile_from_state(state), done_bits_from_state(state)
        lab_rem = state[-3:-1] * LAB_NORM          # 2 chiều lab đứng ngay trước chiều thời gian
        self.n_solves += 1
        _, by_first = plan(profile, done, wait, MEAN_SERVICE, float(max(lab_rem)), first_allowed=set(allowed))
        if not by_first:                           # mask thật cho phép hành động ngoài luật (không xảy ra) -> Greedy
            return int(self.greedy.act(state, mask, eps))
        return int(min(by_first, key=lambda a: (round(by_first[a], 9), wait[a], a)))

    def save(self, filename: str) -> None:
        with open(filename, "wb") as f:
            pickle.dump({"state_size": self.state_size, "action_size": self.action_size}, f)

    def load(self, filename: str) -> None:
        pass
