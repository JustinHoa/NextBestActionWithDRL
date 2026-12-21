import numpy as np
import pandas as pd
import json
import os

from common.env_common import load_arrival_times, sample_start_idx
from common.env_common import CONCLUSION_IDX, LAB_RESULT_DELAYS, new_lab_ready, lab_features, lab_wait_before_conclusion
from common.env_common import TIME_NORM, compute_arrival_end_idx, ServiceTimeSampler, terminal_reward
from common.env_common import activity_info_path as _default_activity_info_path, service_start, result_ready
from common.env import TIME_REWARD_SCALE

class DynamicQueueEnv:
    """
    Environment with Dynamic Queue Constraints:
    - Base max queue = 2 × resource for each activity
    - When all concurrent activities in a group are full:
      * Find action with shortest avg waiting time
      * Temporarily expand its max_queue to 3 × resource
      * After patient completes that action, revert to 2 × resource
    - No mock action needed (always has at least one available action)
    - Applies only to concurrent activities (Cluster 1 & 2)
    """
    
    def __init__(self, state_size, action_size, data_path, activity_info_path=None):
        # khớp simulator: cùng file cấu hình (V2 / APIN_ACTIVITY_JSON) thay vì đọc cứng activity_info.json
        if activity_info_path is None:
            activity_info_path = _default_activity_info_path()
        self.state_size = state_size  # 87 dimensions
        self.action_size = action_size  # 21 activities (no mock)
        self.WIN_REWARD = 100.0
        self.total_time = 0.0
        # "paper" = Eq.1 + Eq.2 (mặc định); "time" = −(thời gian thực của bước)/TIME_REWARD_SCALE,
        # giống reward của huấn luyện vòng kín (pipeline đặt thuộc tính này)
        self.reward_mode = "paper"
        
        # Load Activity Info
        if not os.path.exists(activity_info_path):
            activity_info_path = os.path.join('..', activity_info_path)
        try:
            with open(activity_info_path, 'r', encoding='utf-8') as f:
                activity_info = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find activity_info.json at {activity_info_path}")
        
        # Load Trace Data
        print(f"📂 DynamicQueueEnv loading data: {data_path}")
        try:
            df = pd.read_csv(data_path)
            full_trace = df.values
            if full_trace.shape[1] == 22:
                self.queue_trace = full_trace[:, 1:]
            else:
                self.queue_trace = full_trace
        except Exception as e:
            print(f"⚠️ Error loading trace: {e}. Using dummy data.")
            self.queue_trace = np.zeros((1058, 21))
        
        self.max_trace_len = len(self.queue_trace)
        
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
        self.activity_names = list(activity_info.keys())   # theo id 1..21 (khớp tên trong event log)
        self.staff_arr = np.array(self.staff)

        # B8: khoảng bệnh nhân thực sự đến; B1: lấy mẫu service time giống simulator
        self.arrival_end_idx = compute_arrival_end_idx(self.queue_trace)
        # B8: thời điểm đến thật (file kèm queue log) -> chọn thời điểm bắt đầu theo đúng phân phối đến
        self.arrival_times = load_arrival_times(data_path)
        self.service_sampler = ServiceTimeSampler(activity_info, self.mean_time_arr)

        # Dynamic Queue Constraints
        self.base_max_queue = 2 * self.staff_arr  # Base: 2 × staff
        self.current_max_queue = self.base_max_queue.copy()
        self.expanded_actions = set()  # Track which actions are currently expanded
        
        # Define concurrent activity groups (indices 0-20)
        self.cluster1_indices = [5, 6, 7, 8, 9]
        self.cluster2_indices = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        self.concurrent_indices = self.cluster1_indices + self.cluster2_indices
        
        # Statistics
        self.expansion_count = 0
    
    def _get_state(self):
        """
        State: [gender, marital, 21 blanks, 21 waiting_times, 21 queue_utilization, 21 is_expanded, 1 norm_time]
        Total: 2 + 21 + 21 + 21 + 21 + 1 = 87 dimensions
        """
        estimated_wait_time = (self.queues * self.mean_time_arr) / self.staff_arr
        norm_wait_time = estimated_wait_time / 200.0
        
        # Queue utilization: current_queue / current_max_queue (0-1)
        queue_utilization = self.queues / self.current_max_queue
        queue_utilization = np.clip(queue_utilization, 0.0, 1.0)
        
        # Expansion indicator: 1 if expanded to 3×resource, 0 otherwise
        is_expanded = np.array([1.0 if i in self.expanded_actions else 0.0 for i in range(21)])
        
        # B2: đồng hồ hệ thống / 1440, giống simulator (env.now / 1440)
        norm_current_time = np.array([(self.start_time_idx + self.total_time) / TIME_NORM])
        
        return np.concatenate((
            self.features,
            self.blanks,
            norm_wait_time,
            queue_utilization,
            is_expanded,
            # A7: thời gian còn lại tới khi có kết quả máu / nước tiểu (ngay trước chiều thời gian)
            lab_features(self.lab_ready, self.start_time_idx + self.total_time),
            norm_current_time
        ))
    
    # ------------------------------------------------------------------ thời gian ở trạm thực tế từ event log
    def load_event_log(self, event_log_path, half_window=30):
        """Chế độ 'empirical': thời gian một bệnh nhân ở trạm a (vào hàng -> xong, gồm chờ + phục vụ + nghỉ trưa)
        lấy từ event log (START = vào hàng, COMPLETE = xong) thay vì công thức hàng × TB / nhân viên + service mẫu.
        R[a, t] = trung bình thời gian ở trạm của những người vào hàng a trong [t − k, t + k], k nhỏ nhất (≤ half_window)
        có dữ liệu; không có -> NaN (dùng lại công thức). State KHÔNG đổi (vẫn đặc trưng như simulator)."""
        ev = pd.read_csv(event_log_path)
        names = list(self.activity_names)
        T = int(max(self.max_trace_len, ev["Timestamp"].max() + 1)) + 1
        R = np.full((21, T), np.nan)
        st = ev[ev["Lifecycle"] == "START"].set_index(["CaseID", "Activity"])["Timestamp"]
        en = ev[ev["Lifecycle"] == "COMPLETE"].set_index(["CaseID", "Activity"])["Timestamp"]
        j = st.to_frame("s").join(en.to_frame("e"), how="inner").reset_index()
        for a, name in enumerate(names):
            g = j[j["Activity"] == name]
            if len(g) == 0:
                continue
            ts, rs = g["s"].to_numpy(float), (g["e"] - g["s"]).to_numpy(float)
            order = np.argsort(ts); ts, rs = ts[order], rs[order]
            cs = np.concatenate([[0.0], np.cumsum(rs)])
            for t in range(T):
                for k in (2, 5, 10, 20, half_window):
                    lo, hi = np.searchsorted(ts, t - k), np.searchsorted(ts, t + k, side="right")
                    if hi > lo:
                        R[a, t] = (cs[hi] - cs[lo]) / (hi - lo)
                        break
        self.empirical_residence = R
        self.wait_mode = "empirical"

    def _get_queues_at(self, t):
        if t < self.max_trace_len:
            return self.queue_trace[t]
        return np.zeros(21)
    
    def _create_goal_mask(self):
        goal_mask = np.ones(21)
        if self.features[0]:  # Male
            goal_mask[8] = 0
            goal_mask[9] = 0
        else:  # Female
            if not self.features[1]:
                goal_mask[8] = 0
        return goal_mask
    
    def reset(self):
        self.total_time = 0.0
        self.features = np.random.randint(0, 2, size=2)
        self.blanks = np.zeros(21)
        self.done = False
        self.goal_mask = self._create_goal_mask()
        # B8: thời điểm đến phân bố đều trong khoảng bệnh nhân thực sự đến
        self.start_time_idx = sample_start_idx(self.arrival_times, self.arrival_end_idx)
        self.queues = self._get_queues_at(self.start_time_idx)
        self.lab_ready = new_lab_ready()   # A7
        
        # Reset dynamic queue state
        self.current_max_queue = self.base_max_queue.copy()
        self.expanded_actions = set()
        self.expansion_count = 0
        
        return self._get_state()
    
    def get_action_mask(self):
        """
        Action mask with dynamic queue capacity expansion.
        When all concurrent activities in a group are full:
        - Find action with shortest avg waiting time
        - Expand its capacity to 3 × resource
        """
        # Start with 21 actions
        mask = np.ones(21, dtype=np.float32)
        
        # Base masking: already completed actions
        for i in range(21):
            if self.blanks[i] == 1:
                mask[i] = 0.0
        
        # Gender/marital constraints
        if self.features[0] == 1:  # Male
            mask[8] = 0.0
            mask[9] = 0.0
        else:  # Female
            if self.features[1] == 0:  # Single
                mask[8] = 0.0
        
        # Dependency rules (prefix ordering)
        prefix_rules = {
            0: [],
            1: [0],
            2: [0, 1],
            3: [0, 1, 2],
            4: [0, 1, 2, 3],
            5: [0, 1, 2, 3, 4],
            6: [0, 1, 2, 3, 4],
            7: [0, 1, 2, 3, 4],
            8: [0, 1, 2, 3, 4],
            9: [0, 1, 2, 3, 4]
        }
        
        for act, deps in prefix_rules.items():
            if any(self.blanks[d] != 1 for d in deps):
                mask[act] = 0.0
        
        # Cluster dependencies
        def check_full(s, e):
            return all(self.blanks[k] == 1 for k in range(s, e))
        
        if self.features[0] == 1:  # Male
            if not check_full(0, 8):
                mask[10:20] = 0.0
            if not (check_full(0, 8) and check_full(10, 20)):
                mask[20] = 0.0
        else:  # Female
            if self.features[1] == 0:  # Single
                if not (check_full(0, 8) and self.blanks[9] == 1):
                    mask[10:20] = 0.0
                if not (check_full(0, 8) and self.blanks[9] == 1 and check_full(10, 20)):
                    mask[20] = 0.0
            else:  # Married
                if not check_full(0, 10):
                    mask[10:20] = 0.0
                if not check_full(0, 20):
                    mask[20] = 0.0
        
        # Dynamic queue capacity management
        # Process each concurrent group separately
        for group_indices in [self.cluster1_indices, self.cluster2_indices]:
            # Get available actions in this group (based on dependency rules)
            available_in_group = [i for i in group_indices if mask[i] == 1.0]
            
            if not available_in_group:
                continue
            
            # Check if all available actions in group are full
            all_full = all(self.queues[i] >= self.current_max_queue[i] for i in available_in_group)
            
            if all_full:
                # Find action with shortest avg waiting time
                wait_times = {}
                for i in available_in_group:
                    wait_times[i] = (self.queues[i] * self.mean_time_arr[i]) / self.staff_arr[i]
                
                shortest_action = min(wait_times, key=wait_times.get)
                
                # Expand capacity for this action to 3 × resource
                self.current_max_queue[shortest_action] = 3 * self.staff_arr[shortest_action]
                self.expanded_actions.add(shortest_action)
                self.expansion_count += 1

                # B15: CHỈ hoạt động vừa được mở rộng là hợp lệ; các hoạt động khác trong cụm đều đầy
                # -> phải bị mask (giống simulator: available_candidates = [shortest_action]).
                # Nhờ vậy mask cũng nhất quán giữa các lần gọi get_action_mask().
                for i in available_in_group:
                    mask[i] = 0.0
                mask[shortest_action] = 1.0
            else:
                # Normal queue capacity constraints
                for i in available_in_group:
                    if self.queues[i] >= self.current_max_queue[i]:
                        mask[i] = 0.0
        
        return mask
    
    def step(self, action):
        if self.done:
            return self._get_state(), 0.0, self.done
        t_before = self.total_time
        
        mask_before = self.get_action_mask()

        # A7: trước Conclusion phải chờ đủ kết quả xét nghiệm (giống simulator)
        if action == CONCLUSION_IDX:
            lab_wait = lab_wait_before_conclusion(self.lab_ready, self.start_time_idx + self.total_time)
            if lab_wait > 0:
                self.total_time += lab_wait
                self.queues = self._get_queues_at(self.start_time_idx + int(self.total_time))
        
        current_q = self.queues[action]
        # w_t(a_t): thời gian chờ ước lượng (reward từng bước, Eq. 1)
        time_action = round((current_q * self.mean_time_arr[action]) / self.staff_arr[action], 2)
        # B1: thời gian thực trôi qua = chờ + được phục vụ
        service_time = self.service_sampler.sample(action)

        # B7: w̄_t tính TẠI THỜI ĐIỂM QUYẾT ĐỊNH t (trước khi nhảy thời gian), đúng Eq. 1
        all_wait = (self.queues * self.mean_time_arr) / self.staff_arr
        valid_idx = np.where(mask_before == 1.0)[0]
        if len(valid_idx) > 0:
            avg_wait = float(np.mean(all_wait[valid_idx]))
        else:
            avg_wait = float(np.mean(all_wait))

        self.blanks[action] = 1
        t_join = self.start_time_idx + self.total_time
        if getattr(self, "wait_mode", "formula") == "empirical":
            ti = int(t_join)
            r = self.empirical_residence[action, ti] if ti < self.empirical_residence.shape[1] else np.nan
            if np.isfinite(r):
                self.total_time += float(r)
                return self._finish_step(action, avg_wait, time_action, t_before)
        # V2: bắt đầu phục vụ rơi vào giờ nghỉ trưa -> chờ tới hết giờ nghỉ (không V2: service_start(t) = t)
        t_abs = self.start_time_idx + self.total_time + time_action
        lunch_wait = service_start(t_abs) - t_abs
        self.total_time += time_action + lunch_wait + service_time

        return self._finish_step(action, avg_wait, time_action, t_before)

    def _finish_step(self, action, avg_wait, time_action, t_before):
        # A7: lấy mẫu xong -> kết quả có sau 60 phút (máu) / 45 phút (nước tiểu)
        if action in LAB_RESULT_DELAYS:
            self.lab_ready[action] = result_ready(action, self.start_time_idx + self.total_time)   # V2: X-ray
        
        # Revert expanded capacity after completing the action
        if action in self.expanded_actions:
            self.current_max_queue[action] = self.base_max_queue[action]
            self.expanded_actions.remove(action)
        
        # Time Travel
        current_trace_idx = self.start_time_idx + int(self.total_time)
        self.queues = self._get_queues_at(current_trace_idx)
        
        # Reward Calculation
        if np.array_equal(self.blanks, self.goal_mask):
            # B13: thưởng cuối Eq. 2, dùng chung cho mọi env (env_common.terminal_reward)
            reward = terminal_reward(self.total_time)
            self.done = True
        else:
            reward = 0.1 * (avg_wait - time_action) - 0.1
            self.done = False
        if self.reward_mode == "time":
            reward = -(self.total_time - t_before) / TIME_REWARD_SCALE
        
        return self._get_state(), reward, self.done
