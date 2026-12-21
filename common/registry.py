"""Registry of the three queue mechanisms (unlimited, static, dynamic): environment for training, simulator,
state and action sizes, and agent classes. Shared by all experiment modules.

Algorithm names: DQN, DDQN, Dueling, PerDQN, MultiStepDQN, Rainbow (learned); FixedOrder, Greedy,
LabFirstGreedy, Random (heuristics). legacy_prefix is the prefix of the agent class names (e.g. "DynamicQueue").
"""
import importlib
import random
from dataclasses import dataclass, field

import numpy as np
import torch

from common.utils import (ACTION_SIZE, STATE_SIZE, STATE_SIZE_STATIC_QUEUE, ACTION_SIZE_STATIC_QUEUE,
                          STATE_SIZE_DYNAMIC_QUEUE, ACTION_SIZE_DYNAMIC_QUEUE)

LEARNING_ALGOS = ["DQN", "DDQN", "Dueling", "PerDQN", "MultiStepDQN", "Rainbow"]
HEURISTIC_ALGOS = ["FixedOrder", "Greedy", "LabFirstGreedy", "Random"]   # LabFirstGreedy: D17
ALGOS = LEARNING_ALGOS + HEURISTIC_ALGOS
# D18 (R1-1): baseline tối ưu hóa — để riêng (chạy theo batch tùy chọn), không nằm trong ALGOS
OPTIM_ALGOS = ["RollingHorizon"]

# hậu tố module agent / tên class (theo đúng các main_* hiện có)
_AGENT_SUFFIX = {
    "DQN": ("dqn", "DQNAgent"),
    "DDQN": ("ddqn", "DDQNAgent"),
    "Dueling": ("dueling", "DuelingAgent"),
    "PerDQN": ("per", "PerAgent"),
    "MultiStepDQN": ("multistep", "MultiStepAgent"),
    "Rainbow": ("rainbow", "RainbowAgent"),
    "FixedOrder": ("fcfs", "FCFSAgent"),
    "Greedy": ("greedy", "GreedyAgent"),
}
# môi trường unlimited (main_1) dùng các agent gốc
_UNLIMITED_AGENTS = {
    "DQN": ("agents.dqn_agent", "DQNAgent"),
    "DDQN": ("agents.ddqn_agent", "DDQNAgent"),
    "Dueling": ("agents.dueling_agent", "DuelingAgent"),
    "PerDQN": ("agents.per_dqn_agent", "PerDqnAgent"),
    "MultiStepDQN": ("agents.multi_step_dqn_agent", "MultiStepDqnAgent"),
    "Rainbow": ("agents.rainbow_agent", "RainbowAgent"),
    "FixedOrder": ("agents.fcfs_agent", "FCFSAgent"),
    "Greedy": ("agents.greedy_agent", "GreedyAgent"),
}


@dataclass(frozen=True)
class EnvSpec:
    key: str
    env_path: tuple          # (module, class) của env train
    sim_path: tuple          # (module, hàm run_*_simulation)
    state_size: int
    action_size: int
    max_steps: int           # giới hạn bước mỗi episode khi train (như main_*)
    legacy_prefix: str       # tiền tố tên thuật toán cũ trong main_* ("" cho unlimited)
    agent_paths: dict = field(default_factory=dict)


def _queue_agents(module_prefix, class_prefix):
    return {a: (f"agents.{module_prefix}_{suf}_agent", f"{class_prefix}{cls}")
            for a, (suf, cls) in _AGENT_SUFFIX.items()}


ENVS = {
    "unlimited": EnvSpec("unlimited", ("common.env", "FillBlanksEnv"),
                         ("simulation.simulation_process", "run_simulation"),
                         STATE_SIZE, ACTION_SIZE, 30, "", dict(_UNLIMITED_AGENTS)),
    "static": EnvSpec("static", ("common.static_queue_env", "StaticQueueEnv"),
                      ("simulation.static_queue_simulation", "run_static_queue_simulation"),
                      STATE_SIZE_STATIC_QUEUE, ACTION_SIZE_STATIC_QUEUE, 60, "StaticQueue",
                      _queue_agents("static_queue", "StaticQueue")),
    "dynamic": EnvSpec("dynamic", ("common.dynamic_queue_env", "DynamicQueueEnv"),
                       ("simulation.dynamic_queue_simulation", "run_dynamic_queue_simulation"),
                       STATE_SIZE_DYNAMIC_QUEUE, ACTION_SIZE_DYNAMIC_QUEUE, 30, "DynamicQueue",
                       _queue_agents("dynamic_queue", "DynamicQueue")),
}


def _load(path):
    module, name = path
    return getattr(importlib.import_module(module), name)


def get_spec(env_key: str) -> EnvSpec:
    if env_key not in ENVS:
        raise ValueError(f"Unknown env '{env_key}'. Choose from {list(ENVS)}")
    return ENVS[env_key]


def make_env(env_key: str, data_path: str):
    spec = get_spec(env_key)
    return _load(spec.env_path)(spec.state_size, spec.action_size, data_path=data_path)


STATE_MODES = {"base": 0, "meanfield": 42}   # D35 phương án 1: số chiều state thêm vào (chỉ unlimited)


def make_agent(env_key: str, algo: str, seed: int = 0, state_mode: str = "base"):
    """Tạo agent đúng class + kích thước state/action như main_* tương ứng. Random -> None.
    state_mode="meanfield" (D35 phương án 1): mạng nhận thêm 42 chiều mean-field (simulator unlimited chèn vào)."""
    spec = get_spec(env_key)
    if state_mode != "base":
        assert state_mode in STATE_MODES and env_key == "unlimited", "state mean-field mới thử ở unlimited"
        assert algo in LEARNING_ALGOS, "state mean-field chỉ dành cho DQN"
        ag = _load(spec.agent_paths[algo])(spec.state_size + STATE_MODES[state_mode], spec.action_size, seed=seed)
        ag.state_mode = state_mode
        return ag
    if algo == "Random":
        return None
    if algo == "ResultsFirstFixedOrder":
        # thứ tự cố định: hoạt động có chờ kết quả làm trước (chờ lâu nhất trước), còn lại theo chỉ số
        from agents.fcfs_agent import FCFSAgent
        from common.env_common import LAB_RESULT_DELAYS
        ag = FCFSAgent(get_spec(env_key).state_size, 21)
        first = sorted(LAB_RESULT_DELAYS, key=lambda a: -LAB_RESULT_DELAYS[a])
        ag.activity_order = list(range(10)) + first + [a for a in range(10, 21) if a not in first]
        return ag
    if algo == "LabFirstGreedy":
        from agents.lab_first_greedy_agent import LabFirstGreedyAgent
        return LabFirstGreedyAgent(make_agent(env_key, "Greedy", seed))
    if algo == "RollingHorizon":
        from agents.rolling_horizon_agent import RollingHorizonAgent
        return RollingHorizonAgent(make_agent(env_key, "Greedy", seed))
    if algo not in spec.agent_paths:
        raise ValueError(f"Unknown algo '{algo}' for env '{env_key}'. Choose from {ALGOS}")
    return _load(spec.agent_paths[algo])(spec.state_size, spec.action_size, seed=seed)


def parse_legacy_algo(name: str):
    """'DynamicQueuePerDQN' -> ('dynamic', 'PerDQN'); 'DQN' -> ('unlimited', 'DQN'); FCFS -> FixedOrder."""
    for spec in sorted(ENVS.values(), key=lambda s: -len(s.legacy_prefix)):
        if spec.legacy_prefix and name.startswith(spec.legacy_prefix):
            rest = name[len(spec.legacy_prefix):]
            break
    else:
        spec, rest = ENVS["unlimited"], name
    rest = "FixedOrder" if rest == "FCFS" else rest
    if rest not in ALGOS:
        raise ValueError(f"Cannot parse legacy algo name '{name}'")
    return spec.key, rest


# ---------------------------------------------------------------- simulate / evaluate

def _get_rng_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def _set_rng_state(st):
    random.setstate(st[0])
    np.random.set_state(st[1])
    torch.set_rng_state(st[2])
    if st[3] is not None:
        torch.cuda.set_rng_state_all(st[3])


def simulate_day(env_key: str, agent, seed: int, num_patients: int = 200,
                 queue_log_path=None, event_log_path=None, verbose=False) -> dict:
    """Chạy simulator 1 ngày (= 1 seed kịch bản) và trả về kết quả chi tiết từng bệnh nhân.

    Trạng thái bộ sinh số (random / numpy / torch) được lưu và khôi phục, nên việc đánh giá
    giữa chừng không làm thay đổi quá trình train. Không ghi file trừ khi truyền đường dẫn.
    """
    spec = get_spec(env_key)
    sim = _load(spec.sim_path)
    st = _get_rng_state()
    try:
        d = sim(num_patients=num_patients, agent=agent, seed=seed, save_logs=False,
                queue_log_path=queue_log_path, event_log_path=event_log_path,
                return_details=True, verbose=verbose)
    finally:
        _set_rng_state(st)
    d["seed"] = int(seed)
    d["num_patients"] = int(num_patients)
    return d


def evaluate_on_days(env_key: str, agent, seeds, num_patients: int = 200) -> dict:
    """Đánh giá 1 policy trên danh sách ngày (seed kịch bản). Cùng seed = cùng bệnh nhân cho mọi policy (CRN).

    Trả về:
      mean_los   trung bình LoS trên mọi bệnh nhân của mọi ngày (= trung bình các ngày vì số bệnh nhân bằng nhau)
      day_means  LoS trung bình từng ngày (đơn vị cho thống kê theo ngày)
      los        mảng [n_days, num_patients] LoS từng bệnh nhân (đơn vị cho kiểm định cặp)
      service    mảng [n_days, num_patients] tổng thời gian phục vụ (cố định theo kịch bản, không phụ thuộc policy)
      wait       los − service: thời gian chờ (hàng đợi + chờ kết quả XN); mean_wait = trung bình
      days       kết quả chi tiết từng ngày (simulate_day)
    """
    days = [simulate_day(env_key, agent, s, num_patients) for s in seeds]
    los = np.array([d["los"] for d in days], dtype=float)
    service = np.array([d["service"] for d in days], dtype=float)
    return {
        "service": service,
        "wait": los - service,
        "mean_wait": float((los - service).mean()),
        "env": env_key,
        "seeds": [int(s) for s in seeds],
        "num_patients": int(num_patients),
        "mean_los": float(los.mean()),
        "day_means": [float(x) for x in los.mean(axis=1)],
        "los": los,
        "days": days,
    }
