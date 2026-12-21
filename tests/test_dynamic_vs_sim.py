"""B15/B17: env dynamic khop chinh simulator dynamic (state + mask tai moi diem quyet dinh)."""
import os, sys, io, contextlib, shutil, glob
SCR = os.path.dirname(os.path.abspath(__file__))
OUTROOT = os.path.join(SCR, "_out"); os.makedirs(OUTROOT, exist_ok=True)
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(REPO); sys.path.insert(0, REPO)
import numpy as np
from common.env_common import TIME_NORM
import simulation.dynamic_queue_simulation as D
from common.dynamic_queue_env import DynamicQueueEnv

ok = True
def chk(n, cond, info=""):
    global ok; ok &= bool(cond); print(f"  {'PASS' if cond else 'FAIL'}  {n} {info}")

OUT = os.path.join(OUTROOT, "sim_out_dyn_vs_sim"); shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
D.RAW_DATA_DIR = OUT; D.EVAL_DATA_DIR = OUT
for seed in (42, 7):
    rec = []
    class Recorder:
        def __init__(self): self.rng = np.random.default_rng(seed)
        def act(self, state, mask, eps=0.0):
            rec.append((state.copy(), mask.copy()))
            return int(self.rng.choice(np.where(mask == 1)[0]))
    with contextlib.redirect_stdout(io.StringIO()):
        D.run_dynamic_queue_simulation(200, Recorder(), f"dvs{seed}", seed, f"DVS{seed}", 0)
    trace = glob.glob(os.path.join(OUT, f"queue_log_200_DVS{seed}*.csv"))[0]
    with contextlib.redirect_stdout(io.StringIO()):
        env = DynamicQueueEnv(87, 21, data_path=trace)
    bad_s = bad_m = n_exp = 0
    for state, mask in rec:
        env.features = state[0:2].astype(int); env.blanks = state[2:23].copy()
        env.goal_mask = env._create_goal_mask(); env.done = False
        env.start_time_idx = 0; env.total_time = state[-1] * TIME_NORM
        _lf = state[-3:-1]; _clk = env.start_time_idx + env.total_time
        env.lab_ready = {10: _clk + _lf[0] * 60.0 if _lf[0] > 0 else None, 11: _clk + _lf[1] * 60.0 if _lf[1] > 0 else None}
        env.queues = np.round(state[23:44] * 200.0 * env.staff_arr / env.mean_time_arr).astype(float)
        is_exp = state[65:86]
        env.expanded_actions = {i for i in range(21) if is_exp[i] == 1.0}
        env.current_max_queue = env.base_max_queue.copy().astype(float)
        for i in env.expanded_actions: env.current_max_queue[i] = 3 * env.staff_arr[i]
        n_exp += bool(env.expanded_actions)
        m_env = env.get_action_mask()          # co the mo rong them (giong simulator truoc khi tao state)
        s_env = env._get_state()
        if not np.array_equal(m_env, mask): bad_m += 1
        if not np.allclose(s_env, state, atol=1e-9): bad_s += 1
    chk(f"[seed {seed}] Mask env == mask simulator", bad_m == 0, f"({bad_m}/{len(rec)} lech; {n_exp} diem co hoat dong dang mo rong)")
    chk(f"[seed {seed}] State env == state simulator", bad_s == 0, f"({bad_s}/{len(rec)} lech)")
print("KET QUA CHUNG:", "PASS" if ok else "FAIL")
