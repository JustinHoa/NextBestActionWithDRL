"""
Sinh trước kịch bản bệnh nhân cho mọi simulator (common random numbers, A2/A4).

Mọi yếu tố ngẫu nhiên của MÔI TRƯỜNG được rút từ một bộ sinh số riêng `rng` (random.Random(seed)),
tách biệt với bộ sinh số mà policy dùng. Nhờ vậy mọi policy chạy cùng seed gặp đúng cùng một tập bệnh nhân:
giới tính, hôn nhân, phương thức thanh toán, service time của 21 hoạt động, khoảng cách đến,
và (nếu có) sức chứa tại từng lần ra quyết định trong 2 cụm.
"""
import json
import os

from common.env_common import N_CONCURRENT, MAX_CLUSTER_DECISIONS, activity_info_path

# ---------------------------------------------------------------------------
# Quy trình bệnh nhân đến (Section 5.1.1): cao điểm buổi sáng trong khung giờ CỐ ĐỊNH ~6 giờ.
#   ARRIVAL_PEAK_FRACTION bệnh nhân đến trong ARRIVAL_PEAK_WINDOW phút đầu, số còn lại trong
#   ARRIVAL_REST_WINDOW phút tiếp theo; khoảng cách giữa hai lần đến ~ Exponential.
# Khung giờ cố định -> N lớn hơn thì cao điểm đông hơn (tải thật sự tăng theo N).
# ---------------------------------------------------------------------------
ARRIVAL_PEAK_FRACTION = 0.6
ARRIVAL_PEAK_WINDOW = 120.0   # phút
ARRIVAL_REST_WINDOW = 240.0   # phút


def mean_interarrival(i, num_patients):
    """Khoảng cách trung bình (phút) từ bệnh nhân thứ i tới bệnh nhân kế tiếp."""
    n_peak = max(1, int(round(ARRIVAL_PEAK_FRACTION * num_patients)))
    n_rest = num_patients - n_peak
    if i < n_peak or n_rest <= 0:
        return ARRIVAL_PEAK_WINDOW / n_peak
    return ARRIVAL_REST_WINDOW / n_rest


_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
with open(activity_info_path(), 'r', encoding='utf-8') as _f:
    _activity_info = json.load(_f)
_id_to_name = {info['id']: name for name, info in _activity_info.items()}
ACTIVITY_NAMES = [_id_to_name[i] for i in range(1, 22)]


def generate_patient_scenarios(num_patients, rng, capacity_kind=None, emergency_prob=None):
    """
    capacity_kind: None | "gauss" | "random"
      - "gauss" : mỗi lần quyết định có 15 mẫu N(0,1)  -> env_common.gauss_capacity_from_normals
      - "random": mỗi lần quyết định có 15 mức {1,2,3} -> env_common.random_capacity_from_levels
    emergency_prob: None | xác suất bệnh nhân là ca cấp cứu (môi trường priority)
    Thứ tự rút số cho mỗi bệnh nhân cố định (không phụ thuộc policy):
      gender, marital, payment_method, 21 service times, interarrival, [mẫu sức chứa], [cấp cứu].
    """
    scenarios = []
    for i in range(num_patients):
        gender = rng.choice(["Male", "Female"])
        marital = rng.choice(["Single", "Married"])
        # Payment: 50% tiền mặt (Cash), 50% chuyển khoản/thẻ (Credit) theo Table 2 của paper
        payment_method = rng.choice(["Cash", "Credit"])
        service_times = {}
        for name in ACTIVITY_NAMES:
            data = _activity_info[name]
            if isinstance(data["mean_time"], dict):
                mean = data["mean_time"][payment_method]
            else:
                mean = data["mean_time"]
            service_times[name] = rng.triangular(mean * 0.8, mean * 1.2, mean)
        # Cao điểm buổi sáng (xem mean_interarrival); 1 lần rút số/bệnh nhân như trước
        interarrival = rng.expovariate(1.0 / mean_interarrival(i, num_patients))
        sc = {"gender": gender, "marital": marital, "payment_method": payment_method,
              "service_times": service_times, "interarrival": interarrival}
        if capacity_kind == "gauss":
            sc["capacity_draws"] = [[rng.gauss(0.0, 1.0) for _ in range(N_CONCURRENT)]
                                    for _ in range(MAX_CLUSTER_DECISIONS)]
        elif capacity_kind == "random":
            sc["capacity_draws"] = [[rng.choice([1, 2, 3]) for _ in range(N_CONCURRENT)]
                                    for _ in range(MAX_CLUSTER_DECISIONS)]
        elif capacity_kind is not None:
            raise ValueError(f"capacity_kind không hợp lệ: {capacity_kind}")
        if emergency_prob is not None:
            sc["is_emergency"] = rng.random() < emergency_prob
        scenarios.append(sc)
    return scenarios
