"""D63: static + unlimited theo V2 như dynamic (nghỉ trưa, ca đến, X-ray chờ đọc phim, file cấu hình theo biến môi trường).

Kiểm tra (APIN_V2=1, cấu hình nhân sự B3p):
  1. simulator và env train đọc CÙNG file cấu hình (nhân sự, thời gian khám) — static, unlimited
  2. simulator V2: không có bệnh nhân đến trong giờ nghỉ 270–330
  3. env train: bắt đầu phục vụ trong giờ nghỉ -> chờ tới 330; X-ray có kết quả sau 30 phút làm việc
  4. static: state + mask env == simulator tại mọi điểm quyết định (như test_dynamic_vs_sim)
  5. reward "time" của static = −thời gian thực / 10 (kể cả bước chờ mock)
"""
import contextlib
import glob
import io
import os
import shutil
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ["APIN_V2"] = "1"
os.environ["APIN_ACTIVITY_JSON"] = os.path.join(REPO, "data", "raw", "staffing", "B3p.json")
os.chdir(REPO)
sys.path.insert(0, REPO)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import env_common as EC  # noqa: E402
import simulation.static_queue_simulation as S  # noqa: E402
import simulation.simulation_process as U  # noqa: E402
from common.static_queue_env import StaticQueueEnv  # noqa: E402
from common.env import FillBlanksEnv, TIME_REWARD_SCALE  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_out", "d63")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
ok = True


def chk(n, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {n} {info}")


assert EC.V2
quiet = contextlib.redirect_stdout(io.StringIO())

# ---------------------------------------------------------------- static: chạy simulator, ghi state/mask
rec = []


class Rec:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, state, mask, eps=0.0):
        rec.append((state.copy(), mask.copy()))
        return int(self.rng.choice(np.where(mask == 1)[0]))


q_s, e_s = os.path.join(OUT, "q_static.csv"), os.path.join(OUT, "e_static.csv")
with quiet:
    S.run_static_queue_simulation(200, Rec(3), seed=11, save_logs=False, queue_log_path=q_s, event_log_path=e_s,
                                  verbose=False)
    env = StaticQueueEnv(68, 22, data_path=q_s)
chk("static: env đọc cùng nhân sự với simulator", list(env.staff_arr) == list(S.staff_arr), f"{list(S.staff_arr)[17]=}")
chk("static: env đọc cùng thời gian khám", np.allclose(env.mean_time_arr, S.mean_times_arr))
chk("static: SA tim = 5 người (B3p)", int(S.staff_arr[17]) == 5)

ev = pd.read_csv(e_s)
first = ev[(ev.Activity == "Registration") & (ev.Lifecycle == "START")].Timestamp
chk("static sim: không ai đến trong giờ nghỉ 270–330", not ((first >= 270) & (first < 330)).any())

bad_s = bad_m = 0
for state, mask in rec:
    env.features = state[0:2].astype(int)
    env.blanks = state[2:23].copy()
    env.goal_mask = env._create_goal_mask()
    env.done = False
    env.start_time_idx = 0
    env.total_time = state[-1] * EC.TIME_NORM
    clk = env.total_time
    lf = state[-3:-1]
    env.lab_ready = EC.new_lab_ready()
    env.lab_ready[10] = clk + lf[0] * 60.0 if lf[0] > 0 else None
    env.lab_ready[11] = clk + lf[1] * 60.0 if lf[1] > 0 else None
    env.queues = np.round(state[23:44] * 200.0 * env.staff_arr / env.mean_time_arr).astype(float)
    m_env = env.get_action_mask()
    s_env = env._get_state()
    bad_m += not np.array_equal(m_env[:21], mask[:21])
    bad_s += not np.allclose(s_env, state, atol=1e-9)
chk("static: mask env == simulator", bad_m == 0, f"({bad_m}/{len(rec)} lệch)")
chk("static: state env == simulator", bad_s == 0, f"({bad_s}/{len(rec)} lệch)")


def lunch_and_xray(env, name):
    """Hàng trống, bắt đầu phút 280 (trong giờ nghỉ) -> bước đầu kết thúc = 330 + service."""
    env.queue_trace = np.zeros_like(env.queue_trace)
    env.reset()
    env.start_time_idx, env.total_time = 280, 0.0
    env.queues = env._get_queues_at(280)
    env.service_sampler.sample = lambda a: 4.0
    env.step(0)
    chk(f"{name}: phục vụ trong giờ nghỉ chờ tới 330", abs(env.start_time_idx + env.total_time - 334.0) < 1e-9,
        f"(kết thúc {env.start_time_idx + env.total_time})")
    env.reset()
    env.start_time_idx, env.total_time = 250, 0.0
    env.queues = env._get_queues_at(250)
    env.blanks[:] = 1
    env.blanks[18] = 0
    env.goal_mask = np.ones(21)
    env.step(18)            # X-ray xong lúc 254 -> 16 phút trước nghỉ + 14 phút sau 330 = 344
    chk(f"{name}: X-ray có kết quả sau 30 phút làm việc", abs(env.lab_ready[18] - 344.0) < 1e-9,
        f"({env.lab_ready[18]})")


with quiet:
    es = StaticQueueEnv(68, 22, data_path=q_s)
lunch_and_xray(es, "static env")

# reward time của static (cả bước mock)
with quiet:
    e2 = StaticQueueEnv(68, 22, data_path=q_s)
e2.reward_mode = "time"
rng = np.random.default_rng(0)
bad = n_mock = 0
for _ in range(30):
    e2.reset()
    for _ in range(60):
        m = e2.get_action_mask()
        a = int(rng.choice(np.where(m == 1)[0]))
        t0 = e2.total_time
        _, r, d = e2.step(a)
        n_mock += a == 21
        bad += abs(r + (e2.total_time - t0) / TIME_REWARD_SCALE) > 1e-9
        if d:
            break
chk("static: reward time = −thời gian thực/10", bad == 0, f"({n_mock} bước mock)")

# ---------------------------------------------------------------- unlimited
q_u, e_u = os.path.join(OUT, "q_unl.csv"), os.path.join(OUT, "e_unl.csv")
with quiet:
    U.run_simulation(200, None, seed=11, save_logs=False, queue_log_path=q_u, event_log_path=e_u, verbose=False)
    eu = FillBlanksEnv(47, 21, data_path=q_u)
chk("unlimited: env đọc cùng nhân sự với simulator", list(eu.staff_arr) == list(U.staff_arr))
chk("unlimited: SA tim = 5 người (B3p)", int(eu.staff_arr[17]) == 5)
ev = pd.read_csv(e_u)
first = ev[(ev.Activity == "Registration") & (ev.Lifecycle == "START")].Timestamp
chk("unlimited sim: không ai đến trong giờ nghỉ", not ((first >= 270) & (first < 330)).any())
with quiet:
    eu2 = FillBlanksEnv(47, 21, data_path=q_u)
lunch_and_xray(eu2, "unlimited env")

print("KET QUA CHUNG:", "PASS" if ok else "FAIL")
