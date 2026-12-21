import simpy
import random
import pandas as pd
import numpy as np
import json
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from simulation.sim_output import save_run_outputs, patient_details
from common.utils import DEVICE
from simulation.scenario_common import generate_patient_scenarios
from common.env_common import LAB_RESULT_DELAYS, new_lab_ready, lab_features, lab_wait_before_conclusion
from common import env_common as _EC

# --- CONFIG ---
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RAW_DATA_DIR = os.path.join(ROOT_DIR, "data", "raw")
EVAL_DATA_DIR = os.path.join(ROOT_DIR, "data", "evaluate")
ACTIVITY_INFO_PATH = _EC.activity_info_path()   # mặc định data/raw/activity_info.json (V2: activity_info_v2.json)

# Load global simulation data
with open(ACTIVITY_INFO_PATH, 'r', encoding='utf-8') as f:
    activity_info = json.load(f)

id_to_name = {info['id']: name for name, info in activity_info.items()}
name_to_id = {name: info['id'] for name, info in activity_info.items()}
activity_names_list = [id_to_name[i] for i in range(1, 22)]

# Precompute arrays
mean_times_arr = []
staff_arr = []
for name in activity_names_list:
    info = activity_info[name]
    staff_arr.append(info['staff'])
    if name == "Payment":
        m = (info["mean_time"]["Cash"] + info["mean_time"]["Credit"]) / 2
    else:
        m = info["mean_time"]
    mean_times_arr.append(m)
mean_times_arr = np.array(mean_times_arr)
staff_arr = np.array(staff_arr)

# Dynamic Queue: base max_queue = 2 × staff, can expand to 3 × staff
base_max_queue_arr = 2 * staff_arr


class DynamicQueueHealthCenter:
    def __init__(self, env):
        self.env = env
        self.resources = {name: simpy.Resource(env, data["staff"]) for name, data in activity_info.items()}
        self.current_patient_count = {name: 0 for name in activity_info}
        self.base_max_queue = {name: 2 * data["staff"] for name, data in activity_info.items()}
        self.current_max_queue = self.base_max_queue.copy()
        self.expanded_actions = set()
        self.finished_patient_count = 0
        self.expansion_count = 0
    
    def get_queue_status_array(self):
        return np.array([self.current_patient_count[name] for name in activity_names_list])
    
    def get_current_max_queue_array(self):
        return np.array([self.current_max_queue[name] for name in activity_names_list])
    
    def is_queue_full(self, activity_name):
        """Check if queue for this activity is full."""
        return self.current_patient_count[activity_name] >= self.current_max_queue[activity_name]
    
    def expand_capacity(self, activity_name):
        """Temporarily expand capacity to 3 × staff."""
        self.current_max_queue[activity_name] = 3 * activity_info[activity_name]["staff"]
        self.expanded_actions.add(activity_name)
        self.expansion_count += 1
    
    def revert_capacity(self, activity_name):
        """Revert capacity back to 2 × staff."""
        if activity_name in self.expanded_actions:
            self.current_max_queue[activity_name] = self.base_max_queue[activity_name]
            self.expanded_actions.remove(activity_name)


class DynamicQueueCoordinator:
    def __init__(self, agent=None, total_sim_time=1440):
        self.agent = agent
        self.total_sim_time = total_sim_time
    
    def predict(self, patient, current_queues_arr, current_time, candidates_names: list, center):
        """Predict next action with dynamic queue capacity expansion."""
        candidate_indices = [name_to_id[name] - 1 for name in candidates_names]
        
        # Check if all queues are full
        available_candidates = [name for name in candidates_names if not center.is_queue_full(name)]
        
        # If all queues full, find action with shortest avg waiting time and expand it
        if not available_candidates:
            wait_times = {}
            for name in candidates_names:
                idx = name_to_id[name] - 1
                wait_times[name] = (current_queues_arr[idx] * mean_times_arr[idx]) / staff_arr[idx]
            
            # B17: hòa -> chọn hoạt động có chỉ số nhỏ nhất (giống env train)
            shortest_action = min(wait_times, key=lambda n: (wait_times[n], name_to_id[n]))
            center.expand_capacity(shortest_action)
            available_candidates = [shortest_action]
        
        # Random agent
        if self.agent is None:
            return random.choice(available_candidates)
        
        # Agent Logic
        raw_wait = (current_queues_arr * mean_times_arr) / staff_arr
        norm_wait = raw_wait / 200.0
        
        # Queue utilization (using current_max_queue)
        current_max_queue_arr = center.get_current_max_queue_array()
        queue_utilization = current_queues_arr / current_max_queue_arr
        queue_utilization = np.clip(queue_utilization, 0.0, 1.0)
        
        # Expansion indicator
        is_expanded = np.array([1.0 if activity_names_list[i] in center.expanded_actions else 0.0 for i in range(21)])
        
        norm_time = np.array([current_time / self.total_sim_time])
        
        # Encode Patient Info
        gender_code = 1 if patient.gender == "Male" else 0
        marital_code = 1 if patient.marital == "Married" else 0
        
        # State: [gender, marital, 21 blanks, 21 waiting_times, 21 queue_utilization, 21 is_expanded, 1 norm_time]
        state = np.concatenate(([gender_code, marital_code], patient.prefix, norm_wait, queue_utilization, is_expanded, lab_features(patient.lab_ready, current_time), norm_time))
        
        # Create Mask (21 actions)
        mask = np.zeros(21)
        available_indices = [name_to_id[name] - 1 for name in available_candidates]
        for idx in available_indices:
            mask[idx] = 1.0
        
        # Agent Act
        # D23: huấn luyện vòng kín cần biết bệnh nhân nào đang quyết định (agent khác không bị ảnh hưởng)
        if hasattr(self.agent, "observe_patient"):
            self.agent.observe_patient(patient.id, float(current_time))
        action_idx = self.agent.act(state, mask, eps=0.0)
        
        # Validate action
        if action_idx not in available_indices:
            return random.choice(available_candidates)
        
        return activity_names_list[action_idx]


class DynamicQueuePatient:
    def __init__(self, env, center, pid, gender, marital, event_log, service_times):
        self.env = env
        self.center = center
        self.id = pid
        self.gender = gender
        self.marital = marital
        self.event_log = event_log
        self.service_times = service_times   # A4: sinh sẵn trong kịch bản
        self.prefix = np.zeros(21)
        self.lab_ready = new_lab_ready()   # A7: thời điểm có kết quả xét nghiệm (None = chưa lấy mẫu)
        self.start_time = 0
        self.end_time = 0
        self.service_total = 0.0   # thời gian phục vụ thật (cố định theo kịch bản, CRN)
        self.lab_wait = 0.0        # chờ kết quả XN trước Conclusion
    
    def do_activity(self, activity_name):
        """Perform an activity."""
        self.event_log.append({"CaseID": self.id, "Activity": activity_name, "Timestamp": self.env.now, "Lifecycle": "START"})
        
        res = self.center.resources[activity_name]
        self.center.current_patient_count[activity_name] += 1
        
        with res.request() as req:
            yield req
            if _EC.V2:                          # V2: nhận người trong giờ nghỉ trưa -> chờ hết giờ nghỉ
                st = _EC.service_start(self.env.now)
                if st > self.env.now:
                    yield self.env.timeout(st - self.env.now)

            # A4/A5: service time lấy từ kịch bản sinh sẵn (common random numbers; Payment 50% Cash/50% Credit)
            duration = self.service_times[activity_name]

            yield self.env.timeout(duration)

            self.service_total += duration

            idx = name_to_id[activity_name] - 1
            self.prefix[idx] = 1
            # A7: lấy mẫu xong -> kết quả có sau 60 phút (máu) / 45 phút (nước tiểu); V2: X-ray 30 phút làm việc
            if idx in LAB_RESULT_DELAYS:
                self.lab_ready[idx] = (_EC.result_ready(idx, self.env.now) if _EC.V2
                                       else self.env.now + LAB_RESULT_DELAYS[idx])
            self.center.current_patient_count[activity_name] -= 1
            
            # Revert expanded capacity after completion
            self.center.revert_capacity(activity_name)
            
            self.event_log.append({"CaseID": self.id, "Activity": activity_name, "Timestamp": self.env.now, "Lifecycle": "COMPLETE"})
    
    def go_process(self, coordinator):
        self.start_time = self.env.now
        
        CLUSTER_1 = ["Eye Examination", "ENT Examination", "Dental Examination", "Gynecological Examination", "Breast Examination"]
        CLUSTER_2 = ["DEXA Bone Density Scan", "Chest X-ray", "In-depth Eye Examination", "General Ultrasound", 
                     "Urine Test", "ENT Endoscopy", "Electrocardiogram (ECG)", "Post-bronchodilator Spirometry", 
                     "Cardiac Ultrasound", "Blood Test"]
        
        # Filter based on gender/marital
        c1 = [a for a in CLUSTER_1 if not ((a == "Gynecological Examination" and (self.gender == "Male" or self.marital == "Single")) 
                                           or (a == "Breast Examination" and self.gender == "Male"))]
        c2 = list(CLUSTER_2)
        
        # Sequential start
        for act in ["Registration", "Payment", "Get Triage Number", "Measure Vital Signs", "General Medicine Examination"]:
            yield self.env.process(self.do_activity(act))
        
        # Cluster 1 with dynamic queue expansion
        while c1:
            q = self.center.get_queue_status_array()
            act = coordinator.predict(self, q, self.env.now, c1, self.center)
            c1.remove(act)
            yield self.env.process(self.do_activity(act))
        
        # Cluster 2 with dynamic queue expansion
        while c2:
            q = self.center.get_queue_status_array()
            act = coordinator.predict(self, q, self.env.now, c2, self.center)
            c2.remove(act)
            yield self.env.process(self.do_activity(act))
        
        # Conclusion — A7: chờ đủ kết quả xét nghiệm rồi mới vào Conclusion
        lab_wait = lab_wait_before_conclusion(self.lab_ready, self.env.now)
        if lab_wait > 0:
            yield self.env.timeout(lab_wait)
            self.lab_wait = float(lab_wait)
        yield self.env.process(self.do_activity("Conclusion"))
        self.end_time = self.env.now
        self.center.finished_patient_count += 1
        # D23: báo bệnh nhân đã xong cho agent huấn luyện vòng kín (agent khác không bị ảnh hưởng)
        if coordinator.agent is not None and hasattr(coordinator.agent, "on_patient_done"):
            coordinator.agent.on_patient_done(self.id, float(self.env.now))


def run_dynamic_queue_simulation(num_patients=200, agent=None, version_output="dynamic_queue", seed=None, model_name="DynamicQueueDQN", gen_id=0,
                                 *, save_logs=True, queue_log_path=None, event_log_path=None, return_details=False, verbose=True):
    """Run simulation with dynamic queue constraints."""
    env = simpy.Environment()
    
    # A4: bộ sinh số của MÔI TRƯỜNG tách riêng khỏi policy (common random numbers)
    env_rng = random.Random(seed)
    scenarios = generate_patient_scenarios(num_patients, env_rng)
    # Bộ sinh số toàn cục giờ chỉ còn được policy dùng
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    
    center = DynamicQueueHealthCenter(env)
    coord = DynamicQueueCoordinator(agent, total_sim_time=1440)
    
    event_logs = []
    queue_logs = []
    patients_list = []
    
    def patient_gen(patient_list_ref):
        if _EC.V2:                              # V2: không nhận khách trong giờ nghỉ trưa
            t_cum = 0.0
            for i, sc in enumerate(scenarios):
                at = _EC.shift_arrival(t_cum)
                if at > env.now:
                    yield env.timeout(at - env.now)
                p = DynamicQueuePatient(env, center, i, sc["gender"], sc["marital"], event_logs, sc["service_times"])
                patient_list_ref.append(p)
                env.process(p.go_process(coord))
                t_cum += sc["interarrival"]
            return
        for i, sc in enumerate(scenarios):
            p = DynamicQueuePatient(env, center, i, sc["gender"], sc["marital"], event_logs, sc["service_times"])
            patient_list_ref.append(p)
            env.process(p.go_process(coord))
            yield env.timeout(sc["interarrival"])
    
    def monitor():
        while center.finished_patient_count < num_patients:
            status = center.current_patient_count.copy()
            status["Time"] = env.now
            queue_logs.append(status)
            yield env.timeout(1.0)
    
    env.process(patient_gen(patients_list))
    env.process(monitor())
    env.run()
    
    # Save logs (tùy chọn: xem simulation/sim_output.py)
    q_path, e_path = save_run_outputs(
        queue_logs, event_logs, patients_list, activity_names_list,
        default_queue_path=os.path.join(RAW_DATA_DIR, f"queue_log_{num_patients}_{model_name}_gen_{gen_id}.csv"),
        default_event_path=os.path.join(EVAL_DATA_DIR, f"event_log_{num_patients}_{model_name}_gen_{gen_id}.csv"),
        save_logs=save_logs, queue_log_path=queue_log_path, event_log_path=event_log_path, verbose=verbose)

    # Statistics
    total_times = [p.end_time - p.start_time for p in patients_list if hasattr(p, 'end_time') and p.end_time > 0]
    avg_time = np.mean(total_times) if total_times else 0

    if verbose:
        print(f"✅ Dynamic Queue Simulation finished.")
        print(f"   Avg Time: {avg_time:.2f} mins")
        print(f"   Total Capacity Expansions: {center.expansion_count}")
        print(f"   Expansion Rate: {center.expansion_count / (num_patients * 21):.2%}")

    if return_details:
        return patient_details(patients_list, avg_time, q_path, e_path, expansions=int(center.expansion_count))
    return avg_time
