"""Kiem tra phan phoi Payment theo Table 2: 50% Cash ~1 phut, 50% Credit ~3 phut."""
import os, sys, random
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(REPO); sys.path.insert(0, REPO)
import numpy as np
import simulation.simulation_process as sp

sc = sp.generate_patient_scenarios(20000, random.Random(123))
meth = np.array([s["payment_method"] for s in sc])
pay = np.array([s["service_times"]["Payment"] for s in sc])
cash, credit = pay[meth == "Cash"], pay[meth == "Credit"]

ok = True
def chk(name, cond, info):
    global ok; ok &= bool(cond); print(f"  {'PASS' if cond else 'FAIL'}  {name}: {info}")

chk("Ty le Cash ~50%", abs((meth == 'Cash').mean() - 0.5) < 0.02, f"{(meth=='Cash').mean():.3f}")
chk("Cash trong [0.8, 1.2]", cash.min() >= 0.8 and cash.max() <= 1.2, f"[{cash.min():.3f}, {cash.max():.3f}], mean={cash.mean():.3f}")
chk("Credit trong [2.4, 3.6]", credit.min() >= 2.4 and credit.max() <= 3.6, f"[{credit.min():.3f}, {credit.max():.3f}], mean={credit.mean():.3f}")
chk("Trung binh Payment ~2 (khop mean dung trong state)", abs(pay.mean() - 2.0) < 0.05, f"{pay.mean():.3f} vs mean_times_arr={sp.mean_times_arr[1]}")
# cac hoat dong khac khong doi: van trong [0.8*mean, 1.2*mean]
bad = 0
for name in sp.activity_names_list:
    if name == "Payment": continue
    m = sp.activity_info[name]["mean_time"]
    v = np.array([s["service_times"][name] for s in sc])
    if v.min() < 0.8*m - 1e-9 or v.max() > 1.2*m + 1e-9 or abs(v.mean() - m) > 0.02*m: bad += 1
chk("20 hoat dong khac van dung phan phoi cu", bad == 0, f"{bad} hoat dong lech")
print("KET QUA CHUNG:", "PASS" if ok else "FAIL")
