"""Run one batch of jobs (common/batches.py), on a local computer or split among several computers.

  python run_batch.py --batch exp1 --list                  # list the jobs and their estimated run time
  python run_batch.py --batch exp1                         # run the whole batch
  python run_batch.py --batch exp1 --part 2/4              # run part 2 of 4 (one part per computer)
  python run_batch.py --batch exp1 --part 2/4 --time-limit 11 --zip exp1_part2.zip

- Finished jobs are skipped and unfinished ones continue, so an interrupted batch is resumed with the same command.
- A failing job is logged with its traceback in batch_logs/<batch>_part<i>of<n>.jsonl; the batch continues.
- --time-limit H: no new job is started after H hours (the running job finishes).
- --zip: packs the result folders of this part, e.g. to download them from a cloud notebook.
"""
import argparse
import json
import os
import sys
import time
import traceback
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # also works with python -I or from another folder
os.environ.setdefault("APIN_V2", "1")   # simulation of the revised paper; must be set before common.env_common is imported

from common.batches import get_batch, split  # noqa: E402


def run_job(job, verbose=True):
    if job["kind"] == "exp1":               # RQ1: DQN variants, published methods, heuristics
        from common.exp1 import run_job as run_exp1
        return run_exp1(job)
    if job["kind"] == "ablation":           # RQ1: controls for repeated retraining
        from common import adapt30
        from common.exp1_ablation import run_job as run_ablation
        adapt30._check_v2()
        return run_ablation(job)
    if job["kind"] == "adapt30":            # RQ2-RQ4: 30 days with changing staffing
        from common.adapt30 import run_job as run_adapt30
        return run_adapt30(job)
    raise ValueError(job["kind"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--part", default="1/1", help="i/n")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--time-limit", type=float, default=None, help="hours")
    ap.add_argument("--zip", default=None)
    ap.add_argument("--log-dir", default="batch_logs")
    a = ap.parse_args(argv)
    i, n = (int(x) for x in a.part.split("/"))
    assert 1 <= i <= n
    parts, load = split(get_batch(a.batch), n)
    mine = parts[i - 1]
    if a.list:
        for k, (p, l) in enumerate(zip(parts, load), 1):
            print(f"part {k}/{n}: {len(p)} jobs, about {l / 60:.1f} hours")
            for j in p:
                print(f"   {j['name']}  ({j.get('est_min')} min) -> {j['out']}")
        return 0

    os.makedirs(a.log_dir, exist_ok=True)
    log_path = os.path.join(a.log_dir, f"{a.batch}_part{i}of{n}.jsonl")
    t0 = time.time()
    n_ok = n_err = n_skip_time = 0
    for j in mine:
        if a.time_limit is not None and (time.time() - t0) / 3600 >= a.time_limit:
            n_skip_time += 1
            continue
        ts = time.time()
        print(f"\n===== [{a.batch} {i}/{n}] {j['name']} =====", flush=True)
        try:
            prog = run_job(j)
            fin = (prog or {}).get("final", {})
            rec = {"job": j["name"], "status": "ok", "minutes": round((time.time() - ts) / 60, 2),
                   "val_los": fin.get("val_los"), "test_los": fin.get("test_los")}
            n_ok += 1
        except Exception as e:      # log the error and continue with the next job
            rec = {"job": j["name"], "status": "error", "minutes": round((time.time() - ts) / 60, 2),
                   "error": repr(e), "traceback": traceback.format_exc()}
            n_err += 1
            print(f"!!! ERROR {j['name']}: {e!r}", flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\n[{a.batch} {i}/{n}] done: {n_ok} ok, {n_err} errors, {n_skip_time} not started (time limit) "
          f"| {(time.time() - t0) / 60:.1f} min | log: {log_path}")
    if a.zip:
        roots = sorted({j["out"] for j in mine})
        with zipfile.ZipFile(a.zip, "w", zipfile.ZIP_DEFLATED) as z:
            for r in roots + [log_path]:
                if os.path.isfile(r):
                    z.write(r)
                for dp, _, fs in os.walk(r):
                    for f_ in fs:
                        z.write(os.path.join(dp, f_))
        print(f"written: {a.zip}")
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
