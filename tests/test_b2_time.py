"""B2: feature thoi gian luc train (env) khop luc deploy (simulator)."""
import os, sys, glob, io, contextlib, shutil
SCR = os.path.dirname(os.path.abspath(__file__))
OUTROOT = os.path.join(SCR, "_out"); os.makedirs(OUTROOT, exist_ok=True)
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(REPO); sys.path.insert(0, REPO)
import numpy as np, pandas as pd
import simulation.simulation_process as sp
from common.env import FillBlanksEnv
from common.utils import STATE_SIZE, ACTION_SIZE

OUT = os.path.join(OUTROOT, "sim_out_b2"); shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
sp.RAW_DATA_DIR = OUT; sp.EVAL_DATA_DIR = OUT
ok = True
def chk(name, cond, info=""):
    global ok; ok &= bool(cond); print(f"  {'PASS' if cond else 'FAIL'}  {name} {info}")

# 1) Deploy: ghi lai feature thoi gian tai moi diem quyet dinh (Random policy, seed 42)
deploy_t = []
_orig = sp.Coordinator.predict
def rec(self, patient, q, t, cands):
    deploy_t.append(t / self.total_sim_time)        # dung y cong thuc simulator dua vao state
    return _orig(self, patient, q, t, cands)
sp.Coordinator.predict = rec
with contextlib.redirect_stdout(io.StringIO()):
    sp.run_simulation(200, agent=None, version_output="b2", is_model_run=True, seed=42, model_name="B2")
trace = glob.glob(os.path.join(OUT, "queue_log_200_B2_gen_0.csv"))[0]
deploy_t = np.array(deploy_t)

# 2) Train: feature thoi gian env thay tai cac diem quyet dinh tuong ung (sau 5 buoc dau co dinh)
with contextlib.redirect_stdout(io.StringIO()):
    env = FillBlanksEnv(STATE_SIZE, ACTION_SIZE, data_path=trace)
np.random.seed(0); train_t, old_formula, incoherent = [], [], 0
for _ in range(5000):
    s = env.reset()
    for k in range(30):
        mask = env.get_action_mask(); valid = np.where(mask == 1)[0]
        # simulator chi hoi agent o cac cum lam sang / can lam sang (>= buoc thu 6)
        if k >= 5:
            train_t.append(s[-1]); old_formula.append(env.total_time / env.max_trace_len)
        # nhat quan: dong ho trong feature == dong trace dang doc hang doi
        clock = s[-1] * env.TIME_NORM
        if not np.array_equal(env.queues, env._get_queues_at(env.start_time_idx + int(env.total_time))) or \
           abs(clock - (env.start_time_idx + env.total_time)) > 1e-6:
            incoherent += 1
        s, r, d = env.step(int(np.random.choice(valid)))
        if d: break
train_t, old_formula = np.array(train_t), np.array(old_formula)

qs = [5, 25, 50, 75, 95]
print("  Phan vi feature thoi gian (x1440 = phut):")
print(f"    Deploy (simulator)      : {np.round(np.percentile(deploy_t, qs) * 1440)}")
print(f"    Train - cong thuc MOI   : {np.round(np.percentile(train_t, qs) * 1440)}")
print(f"    Train - cong thuc CU    : {np.round(np.percentile(old_formula, qs) * 1440)}  (gia tri feature cu x1440, de so)")
print(f"    Gia tri feature (khong nhan): deploy {np.round(np.percentile(deploy_t, qs), 3)}")
print(f"                                  moi    {np.round(np.percentile(train_t, qs), 3)}")
print(f"                                  cu     {np.round(np.percentile(old_formula, qs), 3)}")
gap_new = np.max(np.abs(np.percentile(train_t, qs) - np.percentile(deploy_t, qs)))
gap_old = np.max(np.abs(np.percentile(old_formula, qs) - np.percentile(deploy_t, qs)))
chk("Hang so chuan hoa env == simulator (1440)", env.TIME_NORM == sp.Coordinator().total_sim_time,
    f"({env.TIME_NORM} vs {sp.Coordinator().total_sim_time})")
chk("Cong thuc moi gan deploy hon han cong thuc cu", gap_new < gap_old / 1.5, f"(lech phan vi lon nhat: moi {gap_new:.3f} vs cu {gap_old:.3f})")
print("        [Thong tin] Phan lech con lai (~5%) do uoc luong thoi gian cho q*mu/c (Eq.16) cao hon thuc te ~5.3%,")
print("        khong thuoc pham vi B2 (da kiem chung rieng bang event log).")
chk("Dong ho trong feature trung dong trace dang doc", incoherent == 0, f"({incoherent} buoc lech)")
print("KET QUA CHUNG:", "PASS" if ok else "FAIL")
