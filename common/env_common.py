"""
Các thành phần dùng chung cho mọi env train (FillBlanksEnv và các env có hàng đợi),
để đảm bảo mọi env tính thời gian GIỐNG NHAU và giống simulator.
"""
import os

import numpy as np

# Hằng số chuẩn hoá đồng hồ hệ thống, PHẢI giống simulator (Coordinator(total_sim_time=1440))
TIME_NORM = 1440.0

# Thưởng cuối (Eq. 2 trong paper), DÙNG CHUNG cho mọi env:
#   R_terminal = R0 + LAMBDA * (1 - min(T, T_MAX) / T_MAX)
TERMINAL_R0 = 50.0
TERMINAL_LAMBDA = 100.0
TERMINAL_T_MAX = 1440.0   # một ngày; không bao giờ bị "chạm trần" kể cả với 500 bệnh nhân


def terminal_reward(total_time):
    """Thưởng khi hoàn thành toàn bộ quy trình (Eq. 2)."""
    t = min(float(total_time), TERMINAL_T_MAX)
    return TERMINAL_R0 + TERMINAL_LAMBDA * (1.0 - t / TERMINAL_T_MAX)


def compute_arrival_end_idx(queue_trace):
    """
    Phút cuối cùng bệnh nhân còn đến (mỗi dòng trace = 1 phút).
    Mọi bệnh nhân khi đến đều qua Registration (cột 0), nên phút cuối cùng Registration còn người
    ≈ thời điểm bệnh nhân cuối cùng đến. Episode chỉ bắt đầu trong [0, arrival_end_idx] để phân phối
    thời điểm đến lúc train khớp với lúc deploy.
    """
    max_len = len(queue_trace)
    reg_busy = np.where(queue_trace[:, 0] > 0)[0]
    if len(reg_busy) > 0:
        return int(reg_busy.max())
    return max(0, max_len - 101)  # dữ liệu dummy/không có Registration: giữ hành vi cũ


# ---------------------------------------------------------------------------
# Chờ kết quả xét nghiệm (A7, Table 2): kết quả máu có sau 60 phút, nước tiểu sau 45 phút kể từ khi
# lấy mẫu xong. Trong lúc chờ bệnh nhân vẫn làm hoạt động khác; CHỈ Conclusion phải chờ đủ kết quả.
# State có thêm 2 chiều: thời gian còn lại tới khi có kết quả máu / nước tiểu, chia LAB_NORM (∈ [0, 1]);
# bằng 0 nếu chưa lấy mẫu hoặc đã có kết quả. Hai chiều này đặt NGAY TRƯỚC chiều thời gian (luôn ở cuối).
# ---------------------------------------------------------------------------
BLOOD_TEST_IDX = 10
URINE_TEST_IDX = 11
CONCLUSION_IDX = 20


def _load_lab_result_delays():
    """Đọc thời gian chờ kết quả từ trường mean_test_time của activity_info.json (nguồn tham số duy nhất)."""
    import json, os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw", "activity_info.json")
    with open(path, "r", encoding="utf-8") as f:
        info = json.load(f)
    by_idx = {int(v["id"]) - 1: float(v.get("mean_test_time", 0) or 0) for v in info.values()}
    delays = {idx: d for idx, d in by_idx.items() if d > 0}
    assert set(delays) == {BLOOD_TEST_IDX, URINE_TEST_IDX}, f"mean_test_time không như mong đợi: {delays}"
    return delays


LAB_RESULT_DELAYS = _load_lab_result_delays()   # {10: 60.0 (máu), 11: 45.0 (nước tiểu)}
LAB_NORM = 60.0
N_LAB_FEATURES = 2

# ---------------------------------------------------------------------------
# Môi trường V2 (thử nghiệm, chỉ bật khi APIN_V2=1; mặc định KHÔNG đổi gì):
#   * phút 0 = 7:00; nghỉ trưa 11:30–12:30 cho MỌI trạm (kể cả Conclusion), không nhận khách lúc nghỉ
#     (bệnh nhân lẽ ra đến trong/sau giờ nghỉ bị lùi 60 phút); ai đang được phục vụ lúc 11:30 thì làm xong;
#   * Chest X-ray có kết quả sau 30 phút LÀM VIỆC của bác sĩ đọc phim (không tính giờ nghỉ);
#     máu / nước tiểu vẫn chạy máy trong giờ nghỉ.
#   * đóng cửa 17:00 (phút 600): chỉ đo (tăng ca), không chuyển ngày.
# ---------------------------------------------------------------------------
V2 = os.environ.get("APIN_V2", "0") == "1"


def activity_info_path():
    """V2 dùng thời gian khám đã rà soát + nhân sự hiệu chỉnh (data/raw/activity_info_v2.json)."""
    override = os.environ.get("APIN_ACTIVITY_JSON")   # thử nghiệm: file cấu hình khác (vd. nhân sự nút cổ chai)
    if override:
        return override
    name = "activity_info_v2.json" if V2 else "activity_info.json"
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw", name)


LUNCH_START, LUNCH_END = 270.0, 330.0
CLOSE_TIME = 600.0
XRAY_IDX = 18
XRAY_READ_MINUTES = 30.0
if V2:
    LAB_RESULT_DELAYS = {**LAB_RESULT_DELAYS, XRAY_IDX: XRAY_READ_MINUTES}


def shift_arrival(t):
    """V2: không nhận khách trong giờ nghỉ -> mọi lần đến từ 11:30 trở đi lùi 60 phút."""
    return t if (not V2 or t < LUNCH_START) else t + (LUNCH_END - LUNCH_START)


def service_start(t):
    """V2: bắt đầu phục vụ trong giờ nghỉ -> chờ tới hết giờ nghỉ."""
    return LUNCH_END if (V2 and LUNCH_START <= t < LUNCH_END) else t


def result_ready(idx, finish):
    """Thời điểm có kết quả. X-ray (V2): 30 phút làm việc, giờ nghỉ trưa không tính."""
    if V2 and idx == XRAY_IDX:
        t, rem = float(finish), XRAY_READ_MINUTES
        if t < LUNCH_START:
            d = min(rem, LUNCH_START - t)
            t, rem = t + d, rem - d
        if rem > 0:
            t = max(t, LUNCH_END) + rem
        return t
    return finish + LAB_RESULT_DELAYS[idx]


def new_lab_ready():
    """Thời điểm (đồng hồ hệ thống) có kết quả của từng xét nghiệm; None = chưa lấy mẫu."""
    if V2:
        return {BLOOD_TEST_IDX: None, URINE_TEST_IDX: None, XRAY_IDX: None}
    return {BLOOD_TEST_IDX: None, URINE_TEST_IDX: None}


def lab_features(lab_ready, clock):
    """2 chiều state: thời gian còn lại tới khi có kết quả (máu, nước tiểu) / LAB_NORM."""
    out = []
    for idx in (BLOOD_TEST_IDX, URINE_TEST_IDX):
        r = lab_ready.get(idx)
        out.append(0.0 if r is None else max(0.0, r - clock) / LAB_NORM)
    return np.array(out, dtype=float)


def lab_wait_before_conclusion(lab_ready, clock):
    """Số phút phải chờ thêm trước khi vào Conclusion (để có đủ kết quả xét nghiệm)."""
    ready = [r for r in lab_ready.values() if r is not None]
    return max(0.0, max(ready) - clock) if ready else 0.0


# ---------------------------------------------------------------------------
# Linear dynamic queue (B16): sức chứa tăng TUYẾN TÍNH THEO THỜI GIAN TRONG NGÀY,
# dùng chung cho simulator và env train (cùng một công thức -> train/deploy nhất quán).
#   Cụm 1 (khám lâm sàng):     1× -> 2× staff
#   Cụm 2 (cận lâm sàng):       2× -> 3× staff
# tăng đều trong LINEAR_RAMP_MINUTES phút đầu ca, sau đó giữ ở mức cuối.
# Sức chứa (số người tối đa ở một hoạt động) = floor(hệ số × staff).
# ---------------------------------------------------------------------------
LINEAR_RAMP_MINUTES = 480.0
CLUSTER1_INDICES = [5, 6, 7, 8, 9]
CLUSTER2_INDICES = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]


def linear_capacity_multipliers(clock):
    """Hệ số sức chứa của 21 hoạt động tại đồng hồ hệ thống `clock` (phút)."""
    frac = min(max(float(clock), 0.0), LINEAR_RAMP_MINUTES) / LINEAR_RAMP_MINUTES
    mult = np.ones(21, dtype=float)
    mult[CLUSTER1_INDICES] = 1.0 + frac
    mult[CLUSTER2_INDICES] = 2.0 + frac
    return mult


def linear_max_queue(clock, staff_arr):
    """Sức chứa nguyên (số người) của 21 hoạt động tại đồng hồ `clock`."""
    return np.floor(linear_capacity_multipliers(clock) * np.asarray(staff_arr, dtype=float) + 1e-9)


# ---------------------------------------------------------------------------
# Gauss / Random dynamic queue (B18): sức chứa được lấy mẫu TẠI MỖI LẦN RA QUYẾT ĐỊNH,
# chỉ áp cho 15 hoạt động đồng thời (cụm 1 + cụm 2). Hoạt động khác: 2× staff (không bị giới hạn khi quyết định).
#   Gauss : cap = clip(staff·(2 + 0.5·z), 1·staff, 3·staff), z ~ N(0, 1)  (tức N(2σ, 0.5σ) cắt về [1σ, 3σ])
#   Random: cap = k·staff, k đều trên {1, 2, 3}
# ---------------------------------------------------------------------------
CONCURRENT_INDICES = CLUSTER1_INDICES + CLUSTER2_INDICES
N_CONCURRENT = len(CONCURRENT_INDICES)        # 15
MAX_CLUSTER_DECISIONS = N_CONCURRENT          # mỗi bệnh nhân có tối đa 15 lần quyết định trong 2 cụm


# ---------------------------------------------------------------------------
# Priority queue (B5): 20% bệnh nhân là ca cấp cứu (Section 5.1.5). Ca cấp cứu được xếp đầu hàng
# (ưu tiên, không ngắt người đang được phục vụ) ở 10 hoạt động cận lâm sàng (cụm 2).
# Env train xấp xỉ thời gian chờ của ca cấp cứu ở 10 hoạt động này bằng 0.
# ---------------------------------------------------------------------------
EMERGENCY_PROB = 0.20
EMERGENCY_ACTIVITY_INDICES = list(CLUSTER2_INDICES)


def gauss_capacity_from_normals(z, staff_arr):
    """z: 15 mẫu N(0,1) (theo thứ tự CONCURRENT_INDICES) -> sức chứa 21 hoạt động."""
    staff = np.asarray(staff_arr, dtype=float)
    cap = 2.0 * staff
    s = staff[CONCURRENT_INDICES]
    cap[CONCURRENT_INDICES] = np.clip(s * (2.0 + 0.5 * np.asarray(z, dtype=float)), s, 3.0 * s)
    return cap


def random_capacity_from_levels(k, staff_arr):
    """k: 15 mức trong {1,2,3} (theo thứ tự CONCURRENT_INDICES) -> sức chứa 21 hoạt động."""
    staff = np.asarray(staff_arr, dtype=float)
    cap = 2.0 * staff
    cap[CONCURRENT_INDICES] = np.asarray(k, dtype=float) * staff[CONCURRENT_INDICES]
    return cap


def apply_cluster_capacity(mask, queues, max_queue, mean_time_arr, staff_arr):
    """
    Áp ràng buộc sức chứa cho 2 cụm hoạt động đồng thời (giống Coordinator.predict của simulator):
      - ứng viên = hoạt động hợp lệ theo luật trong cụm; còn chỗ = queue < sức chứa;
      - nếu mọi ứng viên đều đầy: chỉ cho phép hoạt động chờ ngắn nhất (Algorithm 3), hòa -> chỉ số nhỏ nhất.
    Trả về mask mới (không sửa mask đầu vào).
    """
    mask = np.array(mask, dtype=np.float32, copy=True)
    for group in (CLUSTER1_INDICES, CLUSTER2_INDICES):
        candidates = [i for i in group if mask[i] == 1.0]
        if not candidates:
            continue
        available = [i for i in candidates if queues[i] < max_queue[i]]
        if not available:
            wait = {i: (queues[i] * mean_time_arr[i]) / staff_arr[i] for i in candidates}
            available = [min(candidates, key=lambda i: (wait[i], i))]
        for i in candidates:
            mask[i] = 1.0 if i in available else 0.0
    return mask


# ---------------------------------------------------------------------------
# Thời điểm đến thật của bệnh nhân (B8 + cao điểm buổi sáng): simulator lưu kèm queue log một file
# "<queue_log>_arrivals.csv"; env train chọn ngẫu nhiên một bệnh nhân trong đó và dùng thời điểm đến
# của người đó làm thời điểm bắt đầu episode -> phân phối thời điểm đến lúc train == lúc deploy.
# ---------------------------------------------------------------------------
def arrivals_sidecar_path(queue_log_path):
    base, ext = os.path.splitext(queue_log_path)
    return base + "_arrivals" + (ext or ".csv")


def write_arrivals_sidecar(queue_log_path, arrival_times):
    """Lưu thời điểm đến (phút) của mọi bệnh nhân, gọi ngay sau khi lưu queue log."""
    path = arrivals_sidecar_path(queue_log_path)
    with open(path, "w", encoding="utf-8") as f:
        f.write("ArrivalTime\n")
        for t in arrival_times:
            f.write(f"{float(t):.6f}\n")
    return path


def load_arrival_times(queue_log_path):
    """Đọc thời điểm đến nếu có file kèm; None nếu không có (trace cũ)."""
    try:
        path = arrivals_sidecar_path(queue_log_path)
    except Exception:
        return None
    if not os.path.exists(path):
        return None
    vals = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=1)
    return vals.astype(float) if len(vals) > 0 else None


def sample_start_idx(arrival_times, arrival_end_idx):
    """Chọn thời điểm bắt đầu episode (phút, số nguyên). Đúng 1 lần rút số ngẫu nhiên."""
    if arrival_times is not None:
        return int(arrival_times[np.random.randint(0, len(arrival_times))])
    return int(np.random.randint(0, arrival_end_idx + 1))   # trace cũ: đều trong khoảng bệnh nhân đến


class ServiceTimeSampler:
    """
    Lấy mẫu service time giống simulator: triangular ±20% quanh trung bình;
    Payment: 50% Cash / 50% Credit theo Table 2 của paper.
    """

    def __init__(self, activity_info, mean_time_arr):
        keys = list(activity_info.keys())
        self.mean_time_arr = np.asarray(mean_time_arr, dtype=float)
        self.payment_idx = keys.index("Payment")
        self.payment_means = (activity_info["Payment"]["mean_time"]["Cash"],
                              activity_info["Payment"]["mean_time"]["Credit"])

    def sample(self, action):
        if action == self.payment_idx:
            mean = self.payment_means[np.random.randint(0, 2)]
        else:
            mean = self.mean_time_arr[action]
        return float(np.random.triangular(mean * 0.8, mean, mean * 1.2))
