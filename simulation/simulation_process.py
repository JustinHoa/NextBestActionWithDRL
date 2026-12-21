import simpy
import random
import time
import json
import pandas as pd
import numpy as np
import torch
import os
import sys

# Thêm đường dẫn root để import được package 'agents' và 'common'
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from simulation.sim_output import save_run_outputs, patient_details
from common.utils import DEVICE, STATE_SIZE, ACTION_SIZE
# Import tất cả các agent để dễ dàng thay đổi
from agents.dqn_agent import DQNAgent
from agents.ddqn_agent import DDQNAgent
from agents.dueling_agent import DuelingAgent
from agents.rainbow_agent import RainbowAgent
from agents.per_dqn_agent import PerDqnAgent
from agents.multi_step_dqn_agent import MultiStepDqnAgent
from simulation.scenario_common import generate_patient_scenarios as _generate_patient_scenarios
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

# Precompute arrays for faster calc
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


def _get_agent_tag(agent) -> str:
    if agent is None:
        return "Random"
    return agent.__class__.__name__


def _unique_csv_path(dir_path: str, filename: str) -> str:
    base_path = os.path.join(dir_path, filename)
    if not os.path.exists(base_path):
        return base_path
    stem, ext = os.path.splitext(filename)
    i = 1
    while True:
        candidate = os.path.join(dir_path, f"{stem}_run{i}{ext}")
        if not os.path.exists(candidate):
            return candidate
        i += 1


# --- CLASSES ---
class HealthCheckCenter:
    def __init__(self, env):
        self.env = env
        self.resources = {name: simpy.Resource(env, data["staff"]) for name, data in activity_info.items()}
        self.current_patient_count = {name: 0 for name in activity_info}
        self.finished_patient_count = 0
        # D35 phương án 1 (state mean-field): bệnh nhân đang trong hệ thống + lịch sử chọn gần đây (chỉ được dùng khi
        # agent có state_mode == "meanfield"; không ảnh hưởng hành vi của agent khác)
        self.active_patients = {}
        self.recent_choices = []          # (thời điểm, chỉ số hoạt động) theo thứ tự thời gian

    def get_queue_status_array(self):
        return np.array([self.current_patient_count[name] for name in activity_names_list])


MF_WINDOW = 10.0        # phút — cửa sổ "tốc độ chọn gần đây"
MF_DEMAND_NORM = 100.0  # chuẩn hoá nhu cầu còn lại (số bệnh nhân)
MF_RATE_NORM = 20.0     # chuẩn hoá số lần chọn trong cửa sổ


def mean_field_features(center, patient, now):
    """D35 phương án 1 — 42 chiều: (1) nhu cầu còn lại: số bệnh nhân KHÁC đang trong hệ thống chưa làm và cần làm từng
    hoạt động (theo nhóm BN) / MF_DEMAND_NORM; (2) tốc độ chọn gần đây: số lần mỗi hoạt động được chọn trong MF_WINDOW phút
    gần nhất / MF_RATE_NORM (≈ hành động trung bình của tác tử khác, Mean Field MARL — Yang et al., ICML 2018)."""
    demand = np.zeros(21)
    for pid, p in center.active_patients.items():
        if pid == patient.id:
            continue
        need = np.ones(21)
        if p.gender == "Male":
            need[8] = need[9] = 0            # phụ khoa, khám vú
        elif p.marital == "Single":
            need[8] = 0
        demand += need * (1 - p.prefix)
    rc = center.recent_choices
    while rc and rc[0][0] < now - MF_WINDOW:
        rc.pop(0)
    rate = np.zeros(21)
    for _, a in rc:
        rate[a] += 1
    return np.concatenate((demand / MF_DEMAND_NORM, rate / MF_RATE_NORM))


class Coordinator:
    def __init__(self, agent=None, total_sim_time=1440, center=None):
        self.agent = agent
        self.total_sim_time = total_sim_time
        self.center = center

    def predict(self, patient, current_queues_arr, current_time, candidates_names: list):
        candidate_indices = [name_to_id[name] - 1 for name in candidates_names]

        # Nếu không có agent, chọn ngẫu nhiên
        if self.agent is None:
            return random.choice(candidates_names) if candidates_names else None

        # Agent Logic
        raw_wait = (current_queues_arr * mean_times_arr) / staff_arr
        norm_wait = raw_wait / 200.0
        norm_time = np.array([current_time / self.total_sim_time])

        # Encode Patient Info
        gender_code = 1 if patient.gender == "Male" else 0
        marital_code = 1 if patient.marital == "Married" else 0

        # A7: thời gian còn lại tới khi có kết quả máu / nước tiểu (ngay trước chiều thời gian)
        lab = lab_features(patient.lab_ready, current_time)
        state = np.concatenate(([gender_code, marital_code], patient.prefix, norm_wait, lab, norm_time))

        # Create Mask
        mask = np.zeros(ACTION_SIZE)
        for idx in candidate_indices: mask[idx] = 1.0

        # G5: baseline cần thứ tự hoạt động đã làm + thời gian đã trôi qua (NBA, FORLAPS) nhận thêm ngữ cảnh.
        # Agent không có observe_context thì không bị ảnh hưởng.
        if hasattr(self.agent, "observe_context"):
            self.agent.observe_context(history=list(patient.history),
                                       elapsed=float(current_time - patient.start_time),
                                       now=float(current_time))

        # D23: huấn luyện vòng kín cần biết bệnh nhân nào đang quyết định (agent khác không bị ảnh hưởng)
        if hasattr(self.agent, "observe_patient"):
            self.agent.observe_patient(patient.id, float(current_time))

        mean_field = getattr(self.agent, "state_mode", "base") == "meanfield"
        if mean_field:
            mf = mean_field_features(self.center, patient, current_time)
            state = np.concatenate((state[:-(len(lab) + 1)], mf, state[-(len(lab) + 1):]))

        # Agent Act (eps=0 for pure exploitation)
        action_idx = self.agent.act(state, mask, eps=0.0)
        if mean_field and action_idx in candidate_indices:
            self.center.recent_choices.append((float(current_time), int(action_idx)))

        if action_idx not in candidate_indices:
            # Fallback an toàn: nếu agent chọn sai, chọn ngẫu nhiên từ các lựa chọn hợp lệ
            return random.choice(candidates_names)

        return activity_names_list[action_idx]


class Patient:
    def __init__(self, env, center, pid, gender, marital, event_log, service_times):
        self.env = env
        self.center = center
        self.id = pid
        self.gender = gender
        self.marital = marital
        self.event_log = event_log  # List to store logs
        # Service time của từng hoạt động được sinh trước (common random numbers),
        # nên không phụ thuộc vào policy hay thứ tự đi khám.
        self.service_times = service_times
        self.prefix = np.zeros(21)
        self.history = []                  # G5: chỉ số hoạt động đã hoàn thành, theo thứ tự thời gian
        self.lab_ready = new_lab_ready()   # A7: thời điểm có kết quả xét nghiệm (None = chưa lấy mẫu)
        self.start_time = 0
        self.end_time = 0
        self.service_total = 0.0   # thời gian phục vụ thật (cố định theo kịch bản, CRN)
        self.lab_wait = 0.0        # chờ kết quả XN trước Conclusion

    def do_activity(self, activity_name):
        # Log Start
        self.event_log.append({"CaseID": self.id, "Activity": activity_name, "Timestamp": self.env.now, "Lifecycle": "START"})

        res = self.center.resources[activity_name]
        self.center.current_patient_count[activity_name] += 1

        with res.request() as req:
            yield req
            if _EC.V2:                          # V2: nhận người trong giờ nghỉ trưa -> chờ hết giờ nghỉ
                st = _EC.service_start(self.env.now)
                if st > self.env.now:
                    yield self.env.timeout(st - self.env.now)
            # Processing time: lấy từ kịch bản đã sinh trước
            duration = self.service_times[activity_name]

            yield self.env.timeout(duration)

            self.service_total += duration

            idx = name_to_id[activity_name] - 1
            # A7: lấy mẫu xong -> kết quả có sau 60 phút (máu) / 45 phút (nước tiểu); V2: X-ray 30 phút làm việc
            if idx in LAB_RESULT_DELAYS:
                self.lab_ready[idx] = (_EC.result_ready(idx, self.env.now) if _EC.V2
                                       else self.env.now + LAB_RESULT_DELAYS[idx])
            self.prefix[idx] = 1
            self.history.append(idx)
            self.center.current_patient_count[activity_name] -= 1

            # Log Complete
            self.event_log.append({"CaseID": self.id, "Activity": activity_name, "Timestamp": self.env.now, "Lifecycle": "COMPLETE"})

    def go_process(self, coordinator):
        # ... (Logic luồng đi khám giữ nguyên như cũ, chỉ rút gọn cho ngắn) ...
        self.start_time = self.env.now
        self.center.active_patients[self.id] = self
        # Định nghĩa Group
        CLUSTER_1 = ["Eye Examination", "ENT Examination", "Dental Examination", "Gynecological Examination", "Breast Examination"]
        CLUSTER_2 = ["DEXA Bone Density Scan", "Chest X-ray", "In-depth Eye Examination", "General Ultrasound",
                     "Urine Test", "ENT Endoscopy", "Electrocardiogram (ECG)", "Post-bronchodilator Spirometry",
                     "Cardiac Ultrasound", "Blood Test"]

        # Filter candidates based on gender/marital
        c1 = [a for a in CLUSTER_1 if not ((a == "Gynecological Examination" and (self.gender == "Male" or self.marital == "Single")) or (a == "Breast Examination" and self.gender == "Male"))]
        c2 = list(CLUSTER_2)

        # 1. Start Seq
        for act in ["Registration", "Payment", "Get Triage Number", "Measure Vital Signs", "General Medicine Examination"]:
            yield self.env.process(self.do_activity(act))

        # 2. Dynamic choice C1
        while c1:
            q = self.center.get_queue_status_array()
            act = coordinator.predict(self, q, self.env.now, c1)
            c1.remove(act)
            yield self.env.process(self.do_activity(act))

        # 3. Dynamic choice C2
        while c2:
            q = self.center.get_queue_status_array()
            act = coordinator.predict(self, q, self.env.now, c2)
            c2.remove(act)
            yield self.env.process(self.do_activity(act))

        # 4. End Seq — A7: chờ đủ kết quả xét nghiệm rồi mới vào Conclusion
        lab_wait = lab_wait_before_conclusion(self.lab_ready, self.env.now)
        if lab_wait > 0:
            yield self.env.timeout(lab_wait)
            self.lab_wait = float(lab_wait)
        yield self.env.process(self.do_activity("Conclusion"))
        self.end_time = self.env.now
        self.center.finished_patient_count += 1
        self.center.active_patients.pop(self.id, None)
        # D23: báo bệnh nhân đã xong cho agent huấn luyện vòng kín (agent khác không bị ảnh hưởng)
        if coordinator.agent is not None and hasattr(coordinator.agent, "on_patient_done"):
            coordinator.agent.on_patient_done(self.id, float(self.env.now))


def generate_patient_scenarios(num_patients, rng):
    """Sinh trước kịch bản bệnh nhân (common random numbers) — xem simulation/scenario_common.py."""
    return _generate_patient_scenarios(num_patients, rng)


def run_simulation(num_patients=200, agent=None, version_output="0", is_model_run=False, seed=None, model_name="", gen_id=0,
                   *, save_logs=True, queue_log_path=None, event_log_path=None, return_details=False, verbose=True):
    """Tùy chọn save_logs / queue_log_path / event_log_path / return_details / verbose: xem simulation/sim_output.py."""
    env = simpy.Environment()  # type: ignore
    # Bộ sinh số của MÔI TRƯỜNG: tách riêng khỏi policy (common random numbers)
    env_rng = random.Random(seed)
    scenarios = generate_patient_scenarios(num_patients, env_rng)
    # Bộ sinh số toàn cục giờ chỉ còn được policy dùng (random.choice của Random, epsilon-greedy...)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    center = HealthCheckCenter(env)
    coord = Coordinator(agent, total_sim_time=1440, center=center)

    event_logs = []
    queue_logs = []
    patients_list = []  # Khởi tạo danh sách bệnh nhân ở đây

    # Generator
    def patient_gen(patient_list_ref):
        if _EC.V2:                              # V2: không nhận khách trong giờ nghỉ trưa
            t_cum = 0.0
            for i, sc in enumerate(scenarios):
                at = _EC.shift_arrival(t_cum)
                if at > env.now:
                    yield env.timeout(at - env.now)
                p = Patient(env, center, i, sc["gender"], sc["marital"], event_logs, sc["service_times"])
                patient_list_ref.append(p)
                env.process(p.go_process(coord))
                t_cum += sc["interarrival"]
            return
        for i, sc in enumerate(scenarios):
            p = Patient(env, center, i, sc["gender"], sc["marital"], event_logs, sc["service_times"])
            patient_list_ref.append(p)  # Thêm bệnh nhân vào danh sách được truyền vào
            env.process(p.go_process(coord))
            yield env.timeout(sc["interarrival"])

    # Monitor
    def monitor():
        while center.finished_patient_count < num_patients:
            status = center.current_patient_count.copy()
            status["Time"] = env.now
            queue_logs.append(status)
            yield env.timeout(1.0)

    env.process(patient_gen(patients_list))  # Truyền danh sách vào generator
    env.process(monitor())
    env.run()

    agent_tag = _get_agent_tag(agent)

    # Determine model name for file naming
    if model_name:
        file_model_name = model_name
    else:
        file_model_name = agent_tag if agent_tag != "Random" else "Random"

    # Special handling for random_base
    is_random_base = (version_output == "random_base")
    # Special handling for FORLAPS and LearningToAct (no gen_id in filename)
    is_offline_model = (version_output in ["forlaps", "learningtoact"])

    # Đường dẫn mặc định (hành vi cũ). Queue log mặc định chỉ ghi khi là lần chạy sinh data
    # cho thế hệ tiếp theo hoặc là lần chạy random.
    default_q = None
    if is_model_run or agent is None:
        if is_random_base:
            default_q = os.path.join(RAW_DATA_DIR, f"queue_log_{num_patients}_random_base.csv")
        elif is_offline_model:
            default_q = os.path.join(RAW_DATA_DIR, f"queue_log_{num_patients}_{file_model_name}.csv")
        else:
            default_q = os.path.join(RAW_DATA_DIR, f"queue_log_{num_patients}_{file_model_name}_gen_{gen_id}.csv")
    if is_random_base:
        e_filename = f"event_log_{num_patients}_random_base.csv"
    else:
        # Parse checkpoint number from version_output if it contains checkpoint info
        checkpoint_num = 0
        if "ep" in version_output:
            import re
            match = re.search(r'ep(\d+)', version_output)
            if match:
                checkpoint_num = int(match.group(1))
        e_filename = f"event_log_{num_patients}_{file_model_name}_gen_{gen_id}_checkpoint_{checkpoint_num}.csv"

    q_path, e_path = save_run_outputs(
        queue_logs, event_logs, patients_list, activity_names_list,
        default_queue_path=default_q, default_event_path=os.path.join(EVAL_DATA_DIR, e_filename),
        unique_event=True, save_logs=save_logs, queue_log_path=queue_log_path,
        event_log_path=event_log_path, verbose=verbose)

    if verbose:
        print(f"✅ Simulation Version '{version_output}' finished.")

    # Trả về thời gian khám trung bình để so sánh
    total_times = [p.end_time - p.start_time for p in patients_list if hasattr(p, 'end_time') and p.end_time > 0]
    avg_time = np.mean(total_times) if total_times else 0
    if return_details:
        return patient_details(patients_list, avg_time, q_path, e_path)
    return avg_time

# --- HELPER FUNCTION: Tự động chọn class Agent ---
def get_agent(algo_name, model_path, state_size, action_size):
    algo_name = algo_name.lower()
    if 'rainbow' in algo_name:
        return RainbowAgent(state_size, action_size)
    elif 'duel' in algo_name:
        return DuelingAgent(state_size, action_size)
    elif 'per' in algo_name:
        return PerDqnAgent(state_size, action_size)
    elif 'multistep' in algo_name:
        return MultiStepDqnAgent(state_size, action_size)
    elif 'ddqn' in algo_name:
        return DDQNAgent(state_size, action_size)
    else:
        # Mặc định là DQN
        return DQNAgent(state_size, action_size)

if __name__ == "__main__":
    # 1. CẤU HÌNH CHẠY TEST
    NUM_PATIENTS = 200        # Số bệnh nhân mỗi lần test
    TEST_SEED = 42            # <--- QUAN TRỌNG: Cố định seed để công bằng
    MODEL_FILENAME = "final_gen3.pth" # Tên file model bạn muốn test
    
    # Danh sách các thuật toán cần test (tên folder trong logs/)
    ALGO_LIST = ["DQN", "DDQN", "Dueling", "PerDQN", "MultiStepDQN", "Rainbow"] 
    
    print(f"--- STARTING EVALUATION (SEED={TEST_SEED}) ---")

    # 2. CHẠY RANDOM (BASELINE) - CHỈ CHẠY 1 LẦN VỚI SEED CỐ ĐỊNH
    print(f"\n[BASELINE] Running Random Agent with Seed {TEST_SEED}...")
    start_time = time.time()
    # Lưu ý: Truyền seed vào đây để đảm bảo môi trường giống hệt các lần sau
    random_avg_time = run_simulation(NUM_PATIENTS, agent=None, version_output="random_base", seed=TEST_SEED)
    print(f"-> Random Avg Time: {random_avg_time:.2f} mins")

    # 3. VÒNG LẶP TEST TỪNG MODEL
    results = []
    
    for algo in ALGO_LIST:
        model_path = os.path.join(ROOT_DIR, "logs", algo, MODEL_FILENAME)
        
        print(f"\n[{algo}] Testing model from: {model_path}")
        
        if not os.path.exists(model_path):
            print(f"⚠️ File not found: {model_path}. Skipping...")
            continue
            
        # Load Agent
        try:
            agent = get_agent(algo, model_path, STATE_SIZE, ACTION_SIZE)
            agent.load(model_path)
            
            # Chạy Simulation với CÙNG MỘT SEED như Random
            t0 = time.time()
            model_avg_time = run_simulation(NUM_PATIENTS, agent=agent, version_output=algo.lower(), seed=TEST_SEED)
            duration = time.time() - t0
            
            # Tính toán độ cải thiện
            improvement = ((random_avg_time - model_avg_time) / random_avg_time) * 100
            
            print(f"-> {algo} Avg Time: {model_avg_time:.2f} mins | Improvement: {improvement:+.2f}%")
            
            results.append({
                "Algorithm": algo,
                "Avg Time (min)": model_avg_time,
                "Improvement (%)": improvement,
                "Real Time (s)": duration
            })
            
        except Exception as e:
            print(f"❌ Error testing {algo}: {e}")

    # 4. TỔNG HỢP KẾT QUẢ
    print("\n" + "="*40)
    print(f"{'SUMMARY REPORT':^40}")
    print("="*40)
    print(f"Baseline (Random): {random_avg_time:.2f} mins")
    print("-" * 40)
    print(f"{'Algorithm':<10} | {'Time':<10} | {'Improve':<10}")
    print("-" * 40)
    
    # Sắp xếp kết quả từ tốt nhất đến tệ nhất
    results.sort(key=lambda x: x["Avg Time (min)"])
    
    for res in results:
        print(f"{res['Algorithm']:<10} | {res['Avg Time (min)']:<10.2f} | {res['Improvement (%)']:<+8.2f}%")
    print("="*40)