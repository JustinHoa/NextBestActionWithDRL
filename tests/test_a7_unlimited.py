"""A7: cho ket qua xet nghiem — simulator unlimited + env.py (+ env == simulator)."""
import os, sys, io, contextlib, shutil, glob
SCR = os.path.dirname(os.path.abspath(__file__))
OUTROOT = os.path.join(SCR, "_out"); os.makedirs(OUTROOT, exist_ok=True)
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(REPO); sys.path.insert(0, REPO)
import numpy as np, pandas as pd
import simulation.simulation_process as sp
from common.env import FillBlanksEnv
from common.env_common import TIME_NORM, LAB_NORM, BLOOD_TEST_IDX, URINE_TEST_IDX, CONCLUSION_IDX
from common.utils import STATE_SIZE, ACTION_SIZE

ok = True
def chk(n, cond, info=""):
    global ok; ok &= bool(cond); print(f"  {'PASS' if cond else 'FAIL'}  {n} {info}")

OUT = os.path.join(OUTROOT, "sim_out_a7"); shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
sp.RAW_DATA_DIR = OUT; sp.EVAL_DATA_DIR = OUT

rec = []
class Recorder:
    def __init__(self): self.rng = np.random.default_rng(0)
    def act(self, state, mask, eps=0.0):
        rec.append((state.copy(), mask.copy()))
        return int(self.rng.choice(np.where(mask == 1)[0]))

def check_sim(label, agent):
    with contextlib.redirect_stdout(io.StringIO()):
        avg = sp.run_simulation(200, agent=agent, version_output=f"a7{label}", is_model_run=True, seed=42, model_name=f"A7{label}")
    ev = pd.read_csv(glob.glob(os.path.join(OUT, f"event_log_200_A7{label}_*.csv"))[0])
    st = ev[ev.Lifecycle == "START"]; co = ev[ev.Lifecycle == "COMPLETE"]
    bad = waited = 0; waits = []
    for cid in ev.CaseID.unique():
        c = co[co.CaseID == cid].set_index("Activity").Timestamp
        conc_start = st[(st.CaseID == cid) & (st.Activity == "Conclusion")].Timestamp.iloc[0]
        last_other = c.drop("Conclusion").max()
        expect = max(last_other, c["Blood Test"] + 60, c["Urine Test"] + 45)
        if abs(conc_start - expect) > 1e-6: bad += 1
        if expect > last_other + 1e-9: waited += 1; waits.append(expect - last_other)
    chk(f"[{label}] Simulator: vao Conclusion dung luc max(xong cuoi, mau+60, nuoc tieu+45)", bad == 0,
        f"({bad}/200 sai; {waited} benh nhan phai cho, TB {np.mean(waits) if waits else 0:.1f} phut; AvgTime {avg:.1f})")
    return avg

check_sim("Random", None)
check_sim("Agent", Recorder())

# 2) Env == simulator
trace = glob.glob(os.path.join(OUT, "queue_log_200_A7Agent_*.csv"))[0]
with contextlib.redirect_stdout(io.StringIO()):
    env = FillBlanksEnv(STATE_SIZE, ACTION_SIZE, data_path=trace)
chk("Kich thuoc state simulator == STATE_SIZE (47)", all(len(s) == STATE_SIZE == 47 for s, _ in rec), f"({len(rec[0][0])})")
bad_s = bad_m = n_lab = 0
for state, mask in rec:
    env.features = state[0:2].astype(int); env.blanks = state[2:23].copy(); env.goal_mask = env._create_goal_mask()
    env.start_time_idx = 0; env.total_time = state[-1] * TIME_NORM; clock = env.total_time
    env.queues = np.round(state[23:44] * 200.0 * env.staff_arr / env.mean_time_arr).astype(float)
    labf = state[44:46]
    env.lab_ready = {BLOOD_TEST_IDX: clock + labf[0] * LAB_NORM if labf[0] > 0 else None,
                     URINE_TEST_IDX: clock + labf[1] * LAB_NORM if labf[1] > 0 else None}
    n_lab += labf.sum() > 0
    if not np.allclose(env._get_state(), state, atol=1e-9): bad_s += 1
    m = np.zeros(21); m[np.where(env.get_action_mask() == 1)[0]] = 1   # env mask gom ca hanh dong ngoai cum dang xet
    if not np.array_equal(m, mask): bad_m += 1
chk("State env == state simulator", bad_s == 0, f"({bad_s}/{len(rec)} lech; {n_lab} diem co ket qua dang cho)")
chk("Mask env == mask simulator", bad_m == 0, f"({bad_m}/{len(rec)} lech)")

# 3) Env: Conclusion cong dung phan cho, dac trung lab dung gia tri
np.random.seed(0); bad_c = bad_f = bad_rng = 0; n_wait = 0
for ep in range(3000):
    s = env.reset()
    for _ in range(30):
        if np.any(s[44:46] < -1e-12) or np.any(s[44:46] > 1 + 1e-12): bad_rng += 1
        m = env.get_action_mask(); a = int(np.random.choice(np.where(m == 1)[0]))
        clock0 = env._clock()
        if a == CONCLUSION_IDX:
            ready = [r for r in env.lab_ready.values() if r is not None]
            expect_wait = max(0.0, max(ready) - clock0)
            t_after_wait = clock0 + expect_wait
            q = env._get_queues_at(env.start_time_idx + int(t_after_wait - env.start_time_idx))
            wait = round(q[a] * env.mean_time_arr[a] / env.staff_arr[a], 2)
            sv = []
            orig = env.service_sampler.sample
            env.service_sampler.sample = lambda x: (sv.append(orig(x)), sv[-1])[1]
            s, r, d = env.step(a)
            env.service_sampler.sample = orig
            if abs(env._clock() - (t_after_wait + wait + sv[0])) > 1e-6: bad_c += 1
            n_wait += expect_wait > 0
        else:
            s, r, d = env.step(a)
            if a == BLOOD_TEST_IDX and abs(s[44] - 1.0) > 1e-9: bad_f += 1
            if a == URINE_TEST_IDX and abs(s[45] - 45 / 60) > 1e-9: bad_f += 1
        if d: break
chk("Env: Conclusion cong dung (cho ket qua + cho hang + phuc vu)", bad_c == 0, f"({bad_c} sai; {n_wait}/3000 episode phai cho ket qua)")
chk("Env: ngay sau lay mau, dac trung = 1.0 (mau) / 0.75 (nuoc tieu)", bad_f == 0, f"({bad_f} sai)")
chk("Env: dac trung lab luon trong [0,1]", bad_rng == 0)
print("KET QUA CHUNG:", "PASS" if ok else "FAIL")
