"""Kiem tra common random numbers (CRN) + cau truc 21 hoat dong cho simulation_process.py.
Khong ghi vao data/ cua repo."""
import os, sys
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_out", "sim_out_crn")
import shutil
shutil.rmtree(OUT, ignore_errors=True)   # tranh doc nham event log cua lan chay truoc
os.makedirs(OUT, exist_ok=True)
os.chdir(REPO)
sys.path.insert(0, REPO)

import numpy as np
import pandas as pd
import simpy
import simulation.simulation_process as sp
from common.env import FillBlanksEnv
from common.utils import STATE_SIZE, ACTION_SIZE
from agents.dqn_agent import DQNAgent

sp.RAW_DATA_DIR = OUT
sp.EVAL_DATA_DIR = OUT

patients, decisions, used = [], [], []   # used: (pid, activity, thoi gian phuc vu thuc te)

class RecPatient(sp.Patient):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        patients.append(self)
sp.Patient = RecPatient

_orig_predict = sp.Coordinator.predict
def rec_predict(self, patient, q, t, cands):
    decisions.append((patient.gender, patient.marital, patient.prefix.copy(), list(cands)))
    return _orig_predict(self, patient, q, t, cands)
sp.Coordinator.predict = rec_predict

# Do thoi gian phuc vu thuc te: thoi diem duoc cap tai nguyen -> thoi diem xong
_orig_timeout = simpy.Environment.timeout
_ctx = {}
_orig_do = sp.Patient.do_activity
def rec_do(self, name):
    gen = _orig_do(self, name)
    # chay generator goc, bat su kien timeout dau tien sau khi duoc cap tai nguyen
    ev = None
    try:
        ev = next(gen)                      # request
        while True:
            res = yield ev
            t0 = self.env.now
            ev = gen.send(res)              # timeout(duration)
            if isinstance(ev, simpy.events.Timeout):
                d = ev._delay
                used.append((self.id, name, d))
    except StopIteration:
        return
sp.Patient.do_activity = rec_do

START = ["Registration", "Payment", "Get Triage Number", "Measure Vital Signs", "General Medicine Examination"]
C1 = ["Eye Examination", "ENT Examination", "Dental Examination", "Gynecological Examination", "Breast Examination"]
C2 = ["Blood Test", "Urine Test", "In-depth Eye Examination", "ENT Endoscopy", "Electrocardiogram (ECG)",
      "Post-bronchodilator Spirometry", "General Ultrasound", "Cardiac Ultrasound", "Chest X-ray", "DEXA Bone Density Scan"]
def expected_set(g, m):
    c1 = [a for a in C1 if not ((a == "Gynecological Examination" and (g == "Male" or m == "Single"))
                                or (a == "Breast Examination" and g == "Male"))]
    return START + c1 + C2 + ["Conclusion"], c1

tenv = FillBlanksEnv(STATE_SIZE, ACTION_SIZE, data_path="data/raw/queue_log_200_random_base.csv")
run_id = [0]

def run(label, agent, seed, n=200):
    patients.clear(); decisions.clear(); used.clear()
    run_id[0] += 1
    tag = f"T{run_id[0]}_{label}"
    avg = sp.run_simulation(n, agent=agent, version_output=f"test_{tag}", seed=seed, model_name=tag)
    files = [os.path.join(OUT, f) for f in os.listdir(OUT) if f.startswith(f"event_log_{n}_{tag}_")]
    assert len(files) == 1, f"Mong doi 1 event log cho {tag}, thay {len(files)}"
    ev = pd.read_csv(files[0])
    scen = [(p.gender, p.marital, round(p.start_time, 9), tuple(round(v, 9) for v in p.service_times.values()))
            for p in sorted(patients, key=lambda p: p.id)]
    # cau truc
    errs = []
    comp = ev[ev.Lifecycle == "COMPLETE"].sort_values(["CaseID", "Timestamp"], kind="stable")
    if sum(p.end_time > 0 for p in patients) != n: errs.append("khong du benh nhan hoan thanh")
    for p in patients:
        seq = comp[comp.CaseID == p.id].Activity.tolist()
        exp, c1 = expected_set(p.gender, p.marital)
        if sorted(seq) != sorted(exp) or seq[:5] != START or set(seq[5:5+len(c1)]) != set(c1) or seq[-1] != "Conclusion":
            errs.append(f"BN {p.id} sai cau truc")
    bad = 0
    for g, m, prefix, cands in decisions:
        tenv.features = np.array([1 if g == "Male" else 0, 1 if m == "Married" else 0]); tenv.blanks = prefix.copy()
        mask = tenv.get_action_mask()
        if {sp.activity_names_list[i] for i in np.where(mask == 1)[0]} != set(cands): bad += 1
    if bad: errs.append(f"{bad} diem quyet dinh lech mask env train")
    # service time thuc te == service time sinh truoc
    st = {p.id: p.service_times for p in patients}
    mism = sum(abs(d - st[pid][name]) > 1e-9 for pid, name, d in used)
    if len(used) != len(comp): errs.append(f"so lan phuc vu do duoc {len(used)} != {len(comp)}")
    if mism: errs.append(f"{mism} lan phuc vu khong dung service time sinh truoc")
    print(f"  [{label:8s} seed={seed}] AvgTime={avg:8.3f} | cau truc+service time: {'PASS' if not errs else 'FAIL ' + str(errs[:3])}")
    return avg, scen, comp[["CaseID", "Activity", "Timestamp"]].reset_index(drop=True)

agent = DQNAgent(STATE_SIZE, ACTION_SIZE)
# checkpoint cu (state 45 chieu) khong con tuong thich sau A7 -> dung DQN moi khoi tao,
# chi can mot policy khong ngau nhien de so voi Random

print("1) Cung seed=42, khac policy:")
a_r, s_r, e_r = run("Random", None, 42)
a_d, s_d, e_d = run("DQN", agent, 42)
print("   -> Kich ban benh nhan (gioi tinh, hon nhan, thoi diem den, 21 service time) giong het:",
      "PASS" if s_r == s_d else "FAIL")
print("   -> Hai policy cho ket qua khac nhau (policy co tac dung):", "PASS" if abs(a_r - a_d) > 1e-6 else "FAIL")

print("2) Cung seed=42, cung policy, chay 2 lan:")
a_r2, s_r2, e_r2 = run("Random", None, 42)
a_d2, s_d2, e_d2 = run("DQN", agent, 42)
print("   -> Random tai lap hoan toan (AvgTime + event log):", "PASS" if a_r == a_r2 and e_r.equals(e_r2) else "FAIL")
print("   -> DQN tai lap hoan toan (AvgTime + event log):", "PASS" if a_d == a_d2 and e_d.equals(e_d2) else "FAIL")

print("3) Khac seed:")
a_7, s_7, _ = run("Random", None, 7)
print("   -> Seed 7 cho kich ban khac seed 42:", "PASS" if s_7 != s_r else "FAIL")

print("\nPhan bo benh nhan seed=42:", pd.Series([s[:2] for s in s_r]).value_counts().to_dict())
