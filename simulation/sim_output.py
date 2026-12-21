"""Ghi kết quả của một lần chạy simulator (dùng chung cho cả 7 simulator).

Tùy chọn của run_*_simulation (keyword, mặc định giữ nguyên hành vi cũ):
  save_logs       True  -> ghi queue log / event log vào đường dẫn mặc định như trước.
                  False -> không ghi file mặc định (dùng khi chỉ đánh giá).
  queue_log_path  đường dẫn queue log tường minh (luôn ghi, kèm file thời điểm đến B8),
                  dùng khi pipeline sinh dữ liệu cho generation sau.
  event_log_path  đường dẫn event log tường minh (luôn ghi).
  return_details  True -> trả về dict có LoS từng bệnh nhân (theo id) để làm kiểm định cặp.
  verbose         False -> không in ra màn hình.
"""
import os

import pandas as pd

from common.env_common import write_arrivals_sidecar


def unique_csv_path(path: str) -> str:
    """Nếu file đã tồn tại thì thêm hậu tố _runN (giữ hành vi cũ của simulation_process)."""
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    i = 1
    while os.path.exists(f"{stem}_run{i}{ext}"):
        i += 1
    return f"{stem}_run{i}{ext}"


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def save_run_outputs(queue_logs, event_logs, patients, activity_names_list, *,
                     default_queue_path=None, default_event_path=None, unique_event=False,
                     save_logs=True, queue_log_path=None, event_log_path=None, verbose=True):
    """Ghi queue log (+ file thời điểm đến) và event log. Trả về (q_path, e_path) đã ghi (None nếu không ghi)."""
    q_target = queue_log_path or (default_queue_path if save_logs else None)
    e_target = event_log_path or (default_event_path if save_logs else None)
    if e_target is not None and unique_event and event_log_path is None:
        e_target = unique_csv_path(e_target)

    q_written = e_written = None
    if q_target is not None and len(queue_logs) > 0:
        df_q = pd.DataFrame(queue_logs)
        cols = ['Time'] + [name for name in activity_names_list if name in df_q.columns]
        _ensure_dir(q_target)
        df_q[cols].to_csv(q_target, index=False)
        # B8: lưu kèm thời điểm đến thật của từng bệnh nhân (env train dùng để chọn thời điểm bắt đầu)
        write_arrivals_sidecar(q_target, [p.start_time for p in sorted(patients, key=lambda p: p.id)])
        q_written = q_target
        if verbose:
            print(f"✅ Saved QueueLog: {q_target}")
    if e_target is not None and len(event_logs) > 0:
        _ensure_dir(e_target)
        pd.DataFrame(event_logs).to_csv(e_target, index=False)
        e_written = e_target
        if verbose:
            print(f"✅ Saved EventLog: {e_target}")
    return q_written, e_written


def patient_details(patients, avg_time, q_path, e_path, **extra):
    """Kết quả chi tiết: LoS từng bệnh nhân theo id (cùng id = cùng bệnh nhân giữa các policy nhờ CRN)."""
    ps = sorted(patients, key=lambda p: p.id)
    details = {
        "avg_time": float(avg_time),
        "patient_id": [p.id for p in ps],
        "arrival": [float(p.start_time) for p in ps],
        "los": [float(p.end_time - p.start_time) for p in ps],
        # LoS = service + lab_wait + chờ hàng đợi/khác. service cố định theo kịch bản (CRN) -> không phụ thuộc policy
        "service": [float(getattr(p, "service_total", float("nan"))) for p in ps],
        "lab_wait": [float(getattr(p, "lab_wait", float("nan"))) for p in ps],
        "queue_log_path": q_path,
        "event_log_path": e_path,
    }
    details.update(extra)
    return details
