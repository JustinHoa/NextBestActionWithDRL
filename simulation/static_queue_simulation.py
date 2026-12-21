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
ACTIVITY_INFO_PATH = _EC.activity_info_path()   # D63: mặc định data/raw/activity_info.json (V2: activity_info_v2.json)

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

# Static Queue: max_queue = 2 × staff
max_queue_arr = 2 * staff_arr


class StaticQueueHealthCenter:
    def __init__(self, env):
        self.env = env
        self.resources = {name: simpy.Resource(env, data["staff"]) for name, data in activity_info.items()}
        self.current_patient_count = {name: 0 for name in activity_info}
        self.max_queue = {name: 2 * data["staff"] for name, data in activity_info.items()}
        self.finished_patient_count = 0
        self.mock_action_count = 0
    
    def get_queue_status_array(self):
        return np.array([self.current_patient_count[name] for name in activity_names_list])
    
    def is_queue_full(self, activity_name):
        """Check if queue for this activity is full."""
        return self.current_patient_count[activity_name] >= self.max_queue[activity_name]


class StaticQueueCoordinator:
    def __init__(self, agent=None, total_sim_time=1440):
        self.agent = agent
        self.total_sim_time = total_sim_time
    
    def predict(self, patient, current_queues_arr, current_time, candidates_names: list, center):
        """Predict next action with queue capacity constraints."""
        candidate_indices = [name_to_id[name] - 1 for name in candidates_names]
        
        # Filter out full queues
        available_candidates = [name for name in candidates_names if not center.is_queue_full(name)]
        
        # If all queues are full, return None (trigger mock action)
        if not available_candidates:
            return None
        
        # Random agent
        if self.agent is None:
            return random.choice(available_candidates)
        
        # Agent Logic
        raw_wait = (current_queues_arr * mean_times_arr) / staff_arr
        norm_wait = raw_wait / 200.0
        
        # Queue utilization
        queue_utilization = current_queues_arr / max_queue_arr
        queue_utilization = np.clip(queue_utilization, 0.0, 1.0)
        
        norm_time = np.array([current_time / self.total_sim_time])
        
        # Encode Patient Info
        gender_code = 1 if patient.gender == "Male" else 0
        marital_code = 1 if patient.marital == "Married" else 0
        
        # State: [gender, marital, 21 blanks, 21 waiting_times, 21 queue_utilization, 1 norm_time]
        state = np.concatenate(([gender_code, marital_code], patient.prefix, norm_wait, queue_utilization, lab_features(patient.lab_ready, current_time), norm_time))
        
        # Create Mask (22 actions: 21 activities + 1 mock)
        mask = np.zeros(22)
        available_indices = [name_to_id[name] - 1 for name in available_candidates]
        for idx in available_indices:
            mask[idx] = 1.0
        
        # Agent Act
        # D23: huấn luyện vòng kín cần biết bệnh nhân nào đang quyết định (agent khác không bị ảnh hưởng)
        if hasattr(self.agent, "observe_patient"):
            self.agent.observe_patient(patient.id, float(current_time))
        action_idx = self.agent.act(state, mask, eps=0.0)
        
        # If agent chose mock action (index 21) or invalid action
        if action_idx == 21 or action_idx not in available_indices:
            return None  # Trigger mock action
        
        return activity_names_list[action_idx]


class StaticQueuePatient:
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
        self.mock_wait_count = 0
    
    def do_activity(self, activity_name):
        """Perform an activity."""
        self.event_log.append({"CaseID": self.id, "Activity": activity_name, "Timestamp": self.env.now, "Lifecycle": "START"})
        
        res = self.center.resources[activity_name]
        self.center.current_patient_count[activity_name] += 1
        
        with res.request() as req:
            yield req
            if _EC.V2:                          # D63 (V2): nhận người trong giờ nghỉ trưa -> chờ hết giờ nghỉ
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
            
            self.event_log.append({"CaseID": self.id, "Activity": activity_name, "Timestamp": self.env.now, "Lifecycle": "COMPLETE"})
    
    def do_mock_action(self):
        """Wait 1 minute when no actions available."""
        self.mock_wait_count += 1
        self.center.mock_action_count += 1
        self.event_log.append({"CaseID": self.id, "Activity": "MOCK_WAIT", "Timestamp": self.env.now, "Lifecycle": "START"})
        yield self.env.timeout(1.0)
        self.event_log.append({"CaseID": self.id, "Activity": "MOCK_WAIT", "Timestamp": self.env.now, "Lifecycle": "COMPLETE"})
    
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
        
        # Cluster 1 with queue constraints
        while c1:
            q = self.center.get_queue_status_array()
            act = coordinator.predict(self, q, self.env.now, c1, self.center)
            
            if act is None:  # All queues full -> mock action
                yield self.env.process(self.do_mock_action())
                continue
            
            c1.remove(act)
            yield self.env.process(self.do_activity(act))
        
        # Cluster 2 with queue constraints
        while c2:
            q = self.center.get_queue_status_array()
            act = coordinator.predict(self, q, self.env.now, c2, self.center)
            
            if act is None:  # All queues full -> mock action
                yield self.env.process(self.do_mock_action())
                continue
            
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


def run_static_queue_simulation(num_patients=200, agent=None, version_output="static_queue", seed=None, model_name="StaticQueueDQN", gen_id=0,
                                *, save_logs=True, queue_log_path=None, event_log_path=None, return_details=False, verbose=True):
    """Run simulation with static queue constraints."""
    env = simpy.Environment()
    
    # A4: bộ sinh số của MÔI TRƯỜNG tách riêng khỏi policy (common random numbers)
    env_rng = random.Random(seed)
    scenarios = generate_patient_scenarios(num_patients, env_rng)
    # Bộ sinh số toàn cục giờ chỉ còn được policy dùng
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    
    center = StaticQueueHealthCenter(env)
    coord = StaticQueueCoordinator(agent, total_sim_time=1440)
    
    event_logs = []
    queue_logs = []
    patients_list = []
    
    def patient_gen(patient_list_ref):
        if _EC.V2:                              # D63 (V2): không nhận khách trong giờ nghỉ trưa
            t_cum = 0.0
            for i, sc in enumerate(scenarios):
                at = _EC.shift_arrival(t_cum)
                if at > env.now:
                    yield env.timeout(at - env.now)
                p = StaticQueuePatient(env, center, i, sc["gender"], sc["marital"], event_logs, sc["service_times"])
                patient_list_ref.append(p)
                env.process(p.go_process(coord))
                t_cum += sc["interarrival"]
            return
        for i, sc in enumerate(scenarios):
            p = StaticQueuePatient(env, center, i, sc["gender"], sc["marital"], event_logs, sc["service_times"])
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
    total_mock_actions = sum(p.mock_wait_count for p in patients_list)

    if verbose:
        print(f"✅ Static Queue Simulation finished.")
        print(f"   Avg Time: {avg_time:.2f} mins")
        print(f"   Total Mock Actions: {total_mock_actions}")
        print(f"   Mock Action Rate: {total_mock_actions / (num_patients * 21):.2%}")

    if return_details:
        return patient_details(patients_list, avg_time, q_path, e_path, mock_actions=int(total_mock_actions))
    return avg_time
