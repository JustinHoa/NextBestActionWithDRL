"""Dữ liệu chung cho các baseline học từ event log (FORLAPS, LearningToAct, NBA, Hundogan, Soliman).

G1/G4: log huấn luyện = BASELINE_LOG_SEEDS (20 ngày Random), tách rời ngày validation/test.
        Có manifest chứa hash code simulator + tham số -> code đổi thì tự sinh lại (không dùng cache cũ).
G3:     thời lượng bước = COMPLETE(hoạt động này) - COMPLETE(hoạt động trước); hoạt động đầu tính từ lúc đến.
        => có cả thời gian chờ kết quả xét nghiệm trước Conclusion; tổng các bước = LoS của bệnh nhân.
"""
import hashlib
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Tuple

import numpy as np
import pandas as pd

from common.experiment_seeds import BASELINE_LOG_SEEDS, TEST_SEEDS, VALIDATION_SEEDS

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_ACTIVITY_INFO = os.path.join(ROOT_DIR, "data", "raw", "activity_info.json")
_SIM_SOURCES = [os.path.join(ROOT_DIR, p) for p in (
    "simulation/simulation_process.py", "simulation/scenario_common.py", "simulation/sim_output.py",
    "common/env_common.py", "data/raw/activity_info.json")]

GYN_IDX, BREAST_IDX = 8, 9
PROFILE_MALE, PROFILE_FEMALE_SINGLE, PROFILE_FEMALE_MARRIED = 0, 1, 2

with open(_ACTIVITY_INFO, encoding="utf-8") as _f:
    NAME_TO_IDX = {name: int(info["id"]) - 1 for name, info in json.load(_f).items()}


@dataclass
class Case:
    """Một bệnh nhân trong log: chuỗi hoạt động theo thứ tự hoàn thành và thời lượng từng bước."""
    case_id: str
    day_seed: int
    acts: List[int]                    # chỉ số hoạt động 0..20 theo thứ tự hoàn thành
    step_durations: List[float]        # G3: COMPLETE_i - COMPLETE_{i-1}; bước 0 tính từ lúc đến
    service_durations: List[float]     # COMPLETE - START của từng hoạt động (chờ hàng + phục vụ)
    arrival: float
    end: float
    profile: int = field(default=PROFILE_MALE)

    @property
    def los(self) -> float:
        return self.end - self.arrival


def profile_of(acts) -> int:
    """Suy ra nhóm bệnh nhân từ trace đầy đủ: có Gynecological -> nữ có gia đình; có Breast -> nữ độc thân; còn lại nam."""
    s = set(acts)
    if GYN_IDX in s:
        return PROFILE_FEMALE_MARRIED
    if BREAST_IDX in s:
        return PROFILE_FEMALE_SINGLE
    return PROFILE_MALE


def profile_from_state(state) -> int:
    """state[0] = giới tính (1 = nam), state[1] = hôn nhân (1 = có gia đình) — giống simulator/env."""
    if state[0] >= 0.5:
        return PROFILE_MALE
    return PROFILE_FEMALE_MARRIED if state[1] >= 0.5 else PROFILE_FEMALE_SINGLE


def done_bits_from_state(state) -> int:
    bits = 0
    for i, v in enumerate(state[2:23]):
        if v >= 0.5:
            bits |= 1 << i
    return bits


def required_bits(profile: int) -> int:
    """Tập hoạt động bắt buộc của nhóm bệnh nhân (bitmask)."""
    full = (1 << 21) - 1
    if profile == PROFILE_MALE:
        return full & ~(1 << GYN_IDX) & ~(1 << BREAST_IDX)
    if profile == PROFILE_FEMALE_SINGLE:
        return full & ~(1 << GYN_IDX)
    return full


def rule_mask(profile: int, done: int) -> np.ndarray:
    """Mask hành động hợp lệ (luật thứ tự + đối tượng) — cùng luật với FillBlanksEnv.get_action_mask."""
    req = required_bits(profile)
    mask = np.zeros(21, dtype=np.float32)
    has = lambda i: bool(done >> i & 1)
    cl1 = [i for i in range(5, 10) if req >> i & 1]
    cl1_done = all(has(i) for i in range(5)) and all(has(i) for i in cl1)
    cl2_done = all(has(i) for i in range(10, 20))
    for a in range(21):
        if not (req >> a & 1) or has(a):
            continue
        if a <= 4:
            ok = all(has(d) for d in range(a))
        elif a <= 9:
            ok = all(has(d) for d in range(5))
        elif a <= 19:
            ok = cl1_done
        else:
            ok = cl1_done and cl2_done
        mask[a] = 1.0 if ok else 0.0
    return mask


@lru_cache(maxsize=None)
def valid_actions(profile: int, done: int) -> Tuple[int, ...]:
    """Như rule_mask nhưng trả về tuple chỉ số hợp lệ, có cache (dùng trong vòng lặp huấn luyện bảng)."""
    return tuple(int(a) for a in np.where(rule_mask(profile, done) > 0)[0])


def reachable_states(profile: int):
    """Mọi tập đã-làm có thể gặp (BFS theo rule_mask), kể cả trạng thái kết thúc."""
    seen, frontier = {0}, [0]
    while frontier:
        nxt = []
        for d in frontier:
            for a in np.where(rule_mask(profile, d) > 0)[0]:
                d2 = d | (1 << int(a))
                if d2 not in seen:
                    seen.add(d2)
                    nxt.append(d2)
        frontier = nxt
    return seen


def _sim_hash() -> str:
    h = hashlib.sha256()
    for p in _SIM_SOURCES:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def _config_hash() -> str:
    """D63: log phụ thuộc cả phiên bản môi trường (V2) và file cấu hình nhân sự đang dùng."""
    from common import env_common as EC
    with open(EC.activity_info_path(), "rb") as f:
        return f"V2={int(EC.V2)}:" + hashlib.sha256(f.read()).hexdigest()


def generate_baseline_logs(out_dir: str, seeds=None, num_patients: int = 200, verbose: bool = True,
                           env: str = "unlimited") -> List[str]:
    """Sinh (hoặc dùng lại nếu còn khớp) event log Random cho các ngày huấn luyện baseline.
    D63: `env` = môi trường hàng chờ của 'bệnh viện' sinh log (log phải đến từ chính quy trình đang vận hành)."""
    from common.registry import simulate_day  # import muộn để tránh vòng import
    seeds = list(BASELINE_LOG_SEEDS if seeds is None else seeds)
    forbidden = set(TEST_SEEDS) | set(VALIDATION_SEEDS)
    if forbidden & set(seeds):
        raise ValueError("Baseline training logs must not use validation/test seeds (leakage)")
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.json")
    want = {"seeds": seeds, "num_patients": num_patients, "sim_hash": _sim_hash(), "policy": "Random"}
    if env != "unlimited" or os.environ.get("APIN_V2") == "1" or os.environ.get("APIN_ACTIVITY_JSON"):
        want.update({"env": env, "config_hash": _config_hash()})      # D63 (giữ nguyên manifest cũ của unlimited V1)
    paths = [os.path.join(out_dir, f"event_log_random_{s}.csv") for s in seeds]
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            have = json.load(f)
        if have == want and all(os.path.exists(p) for p in paths):
            return paths
    for s, p in zip(seeds, paths):
        simulate_day(env, None, s, num_patients, event_log_path=p)
        if verbose:
            print(f"  baseline log seed={s} -> {os.path.relpath(p, ROOT_DIR)}")
    with open(manifest_path, "w") as f:
        json.dump(want, f, indent=1)
    return paths


def parse_event_log(path: str, day_seed: int = -1) -> List[Case]:
    """Đọc một event log (CaseID, Activity, Timestamp, Lifecycle) thành danh sách Case.

    Thứ tự sự kiện trong file là thứ tự thời gian thật (simulator ghi lần lượt), nên giữ nguyên thứ tự dòng.
    """
    df = pd.read_csv(path)
    cases = []
    for cid, g in df.groupby("CaseID", sort=True):
        starts, acts, svc, completes = {}, [], [], []
        arrival = None
        for act, ts, lc in zip(g["Activity"], g["Timestamp"], g["Lifecycle"]):
            ts = float(ts)
            if arrival is None:
                arrival = ts
            if act not in NAME_TO_IDX:      # D64: MOCK_WAIT (static: chờ khi mọi trạm đầy) — thời gian chờ đã nằm
                continue                    # trong bước kế tiếp (COMPLETE -> COMPLETE)
            if lc == "START":
                starts[act] = ts
            elif lc == "COMPLETE":
                acts.append(NAME_TO_IDX[act])
                svc.append(ts - starts.pop(act))
                completes.append(ts)
        if not acts:
            continue
        prev = [arrival] + completes[:-1]
        steps = [c - p for c, p in zip(completes, prev)]
        cases.append(Case(case_id=f"{day_seed}:{cid}", day_seed=day_seed, acts=acts, step_durations=steps,
                          service_durations=svc, arrival=arrival, end=completes[-1], profile=profile_of(acts)))
    return cases


def load_baseline_cases(out_dir: str, seeds=None, num_patients: int = 200, verbose: bool = True,
                        env: str = "unlimited") -> List[Case]:
    seeds = list(BASELINE_LOG_SEEDS if seeds is None else seeds)
    paths = generate_baseline_logs(out_dir, seeds, num_patients, verbose, env=env)
    cases = []
    for s, p in zip(seeds, paths):
        cases.extend(parse_event_log(p, day_seed=s))
    return cases
