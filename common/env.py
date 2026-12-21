import numpy as np
import pandas as pd
import json
import os

from common.env_common import load_arrival_times, sample_start_idx
from common.env_common import (TIME_NORM, compute_arrival_end_idx, ServiceTimeSampler, terminal_reward,
                               CONCLUSION_IDX, LAB_RESULT_DELAYS, new_lab_ready, lab_features,
                               lab_wait_before_conclusion)
from common.env_common import activity_info_path as _default_activity_info_path, service_start, result_ready

TIME_REWARD_SCALE = 10.0


class FillBlanksEnv:
    def __init__(self, state_size, action_size, data_path, activity_info_path=None):
        # D63: khớp simulator — cùng file cấu hình (V2 / APIN_ACTIVITY_JSON) thay vì đọc cứng activity_info.json
        if activity_info_path is None:
            activity_info_path = _default_activity_info_path()
        self.state_size = state_size
        self.action_size = action_size
        self.WIN_REWARD = 100.0
        self.total_time = 0.0
        # D22 (thử nghiệm): "paper" = Eq.1 + Eq.2 (mặc định); "time" = −(thời gian thực của bước)/TIME_REWARD_SCALE
        # (chờ XN + chờ hàng + phục vụ) -> tổng reward một episode = −LoS/TIME_REWARD_SCALE. Pipeline đặt thuộc tính này.
        self.reward_mode = "paper"

        # Load Activity Info
        if not os.path.exists(activity_info_path):
            activity_info_path = os.path.join('..', activity_info_path) # Fallback
        try:
            with open(activity_info_path, 'r', encoding='utf-8') as f:
                activity_info = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find activity_info.json at {activity_info_path}")

        # Load Trace Data
        print(f" Env loading data: {data_path}")
        try:
            df = pd.read_csv(data_path)
            full_trace = df.values
            if full_trace.shape[1] == 22:
                self.queue_trace = full_trace[:, 1:] 
            else:
                self.queue_trace = full_trace
        except Exception as e:
            print(f" Error loading trace: {e}. Using dummy data.")
            self.queue_trace = np.zeros((1058, 21))

        self.max_trace_len = len(self.queue_trace)

        # Khoảng thời gian bệnh nhân thực sự đến (xem env_common.compute_arrival_end_idx)
        self.arrival_end_idx = compute_arrival_end_idx(self.queue_trace)
        # B8: thời điểm đến thật (file kèm queue log) -> chọn thời điểm bắt đầu theo đúng phân phối đến
        self.arrival_times = load_arrival_times(data_path)

        # Prepare computation arrays
        self.mean_time = []
        self.staff = []
        for key in activity_info.keys():
            self.staff.append(activity_info[key]["staff"])
            if key == "Payment":
                t = (activity_info[key]["mean_time"]["Cash"] + activity_info[key]["mean_time"]["Credit"]) / 2
                self.mean_time.append(t)
            else:
                self.mean_time.append(activity_info[key]["mean_time"])
        
        self.mean_time_arr = np.array(self.mean_time)
        self.staff_arr = np.array(self.staff)

        # Lấy mẫu service time giống simulator (xem env_common.ServiceTimeSampler)
        self.service_sampler = ServiceTimeSampler(activity_info, self.mean_time_arr)
        self.payment_idx = self.service_sampler.payment_idx

    # Hằng số chuẩn hoá thời gian, PHẢI giống simulator (Coordinator(total_sim_time=1440))
    TIME_NORM = TIME_NORM

    def _get_state(self):
        estimated_wait_time = (self.queues * self.mean_time_arr) / self.staff_arr
        norm_wait_time = estimated_wait_time / 200.0
        # s_time = đồng hồ hệ thống hiện tại (phút kể từ lúc mở cửa) / 1440, giống simulator (env.now / 1440).
        # Đồng hồ hệ thống = thời điểm bệnh nhân đến (start_time_idx, 1 dòng trace = 1 phút) + thời gian đã trôi qua.
        norm_current_time = np.array([self._clock() / self.TIME_NORM])
        # A7: thời gian còn lại tới khi có kết quả máu / nước tiểu (đặt ngay trước chiều thời gian)
        lab = lab_features(self.lab_ready, self._clock())
        return np.concatenate((self.features, self.blanks, norm_wait_time, lab, norm_current_time))

    def _clock(self):
        """Đồng hồ hệ thống (phút kể từ lúc mở cửa)."""
        return self.start_time_idx + self.total_time
        
    def _estimated_wait_vector(self):
        """Thời gian chờ ước lượng q·μ/c của 21 hoạt động (Eq. 16). Env priority ghi đè cho ca cấp cứu."""
        return (self.queues * self.mean_time_arr) / self.staff_arr

    def _sample_service_time(self, action):
        """Service time ngẫu nhiên, cùng phân phối với simulator."""
        return self.service_sampler.sample(action)

    def _get_queues_at(self, t):
        if t < self.max_trace_len:
            return self.queue_trace[t]
        return np.zeros(self.action_size)

    def _create_goal_mask(self):
        goal_mask = np.ones(self.action_size)
        if self.features[0]: # Male
            goal_mask[8] = 0; goal_mask[9] = 0
        else: # Female
            if not self.features[1]: goal_mask[8] = 0
        return goal_mask

    def reset(self):
        self.total_time = 0.0
        self.features = np.random.randint(0, 2, size=2)
        self.blanks = np.zeros(self.action_size)
        self.done = False
        self.goal_mask = self._create_goal_mask()
        # Thời điểm đến: phân bố đều trong khoảng bệnh nhân thực sự đến [0, arrival_end_idx]
        self.start_time_idx = sample_start_idx(self.arrival_times, self.arrival_end_idx)
        self.queues = self._get_queues_at(self.start_time_idx)
        self.lab_ready = new_lab_ready()   # A7
        return self._get_state()

    def get_action_mask(self):
        # (Logic mask giữ nguyên từ code gốc của bạn)
        mask = np.ones(self.action_size, dtype=np.float32)
        for i in range(self.action_size):
            if self.blanks[i] == 1: mask[i] = 0.0
        if self.features[0] == 1: mask[8]=0.0; mask[9]=0.0
        else: 
            if self.features[1] == 0: mask[8]=0.0

        prefix_rules = {0: [], 1: [0], 2: [0,1], 3: [0,1,2], 4: [0,1,2,3], 5: [0,1,2,3,4], 6: [0,1,2,3,4], 7: [0,1,2,3,4], 8: [0,1,2,3,4], 9: [0,1,2,3,4]}
        for act, deps in prefix_rules.items():
            if any(self.blanks[d] != 1 for d in deps): mask[act] = 0.0

        def check_full(s, e): return all(self.blanks[k] == 1 for k in range(s, e))
        if self.features[0] == 1:
            if not check_full(0,8): mask[10:20] = 0.0
            if not (check_full(0,8) and check_full(10,20)): mask[20] = 0.0
        else:
            if self.features[1] == 0:
                if not (check_full(0,8) and self.blanks[9]==1): mask[10:20]=0.0
                if not (check_full(0,8) and self.blanks[9]==1 and check_full(10,20)): mask[20]=0.0
            else:
                if not check_full(0,10): mask[10:20]=0.0
                if not check_full(0,20): mask[20]=0.0
        return mask

    def step(self, action):
        if self.done: return self._get_state(), 0.0, self.done

        # Mask tại thời điểm ra quyết định (trước khi cập nhật blanks)
        mask_before = self.get_action_mask()
        t_before = self.total_time

        # A7: trước Conclusion phải chờ đủ kết quả xét nghiệm (giống simulator)
        if action == CONCLUSION_IDX:
            lab_wait = lab_wait_before_conclusion(self.lab_ready, self._clock())
            if lab_wait > 0:
                self.total_time += lab_wait
                self.queues = self._get_queues_at(self.start_time_idx + int(self.total_time))

        # Thời gian chờ ước lượng của 21 hoạt động tại thời điểm quyết định (Eq. 16)
        all_wait = self._estimated_wait_vector()
        # w_t(a_t): thời gian chờ ước lượng (dùng cho reward từng bước, Eq. 1)
        time_action = round(all_wait[action], 2)
        # Thời gian thực trôi qua = chờ + được phục vụ
        service_time = self._sample_service_time(action)

        # w̄_t: thời gian chờ trung bình của các hành động hợp lệ, tính TẠI THỜI ĐIỂM QUYẾT ĐỊNH t
        # (cùng thời điểm với w_t(a_t), đúng Eq. 1) — phải tính trước khi nhảy thời gian.
        valid_idx = np.where(mask_before == 1.0)[0]
        if len(valid_idx) > 0:
            avg_wait = float(np.mean(all_wait[valid_idx]))
        else:
            avg_wait = float(np.mean(all_wait))

        self.blanks[action] = 1
        # D63 (V2): bắt đầu phục vụ rơi vào giờ nghỉ trưa -> chờ tới hết giờ nghỉ (không V2: service_start(t) = t)
        t_abs = self._clock() + time_action
        self.total_time += time_action + (service_start(t_abs) - t_abs) + service_time

        # A7: lấy mẫu xong -> kết quả có sau 60 phút (máu) / 45 phút (nước tiểu); V2: X-ray 30 phút làm việc
        if action in LAB_RESULT_DELAYS:
            self.lab_ready[action] = result_ready(action, self._clock())

        # Time Travel
        current_trace_idx = self.start_time_idx + int(self.total_time)
        self.queues = self._get_queues_at(current_trace_idx)

        # Reward Calculation
        if self.reward_mode == "time":
            reward = -(self.total_time - t_before) / TIME_REWARD_SCALE
            self.done = bool(np.array_equal(self.blanks, self.goal_mask))
        elif np.array_equal(self.blanks, self.goal_mask):
            # B13: thưởng cuối Eq. 2, dùng chung cho mọi env (env_common.terminal_reward)
            reward = terminal_reward(self.total_time)
            self.done = True
        else:
            reward = 0.1 * (avg_wait - time_action) - 0.1
            self.done = False

        return self._get_state(), reward, self.done