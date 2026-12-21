"""D63 — Staffing-aware counterfactual replay: dựng lại queue log của một ngày dưới nhân sự mới, CHỈ từ log.

Mỗi trạm (FIFO, c bàn, giờ nghỉ trưa V2) xử lý độc lập:
  B1 suy thời gian khám: phát lại hàng FIFO với c cũ -> giờ bắt đầu khám = service_start(max(vào hàng, bàn rảnh sớm nhất));
     thời gian khám = COMPLETE − giờ bắt đầu khám.
  B2 phát lại với c' bàn mới, giữ nguyên giờ vào hàng và thời gian khám.
  B3 sức chứa cap_mult·c' (dynamic, static: 2; unlimited: None = không giới hạn): người đến khi trạm đầy được cho vào muộn hơn (FIFO bên ngoài) — giữ tổng số lượt khám.
Số người ở trạm tại phút t = số lượt đã vào trạm (≤ t) và chưa khám xong (> t)  (như monitor của simulator).
"""
import heapq
import json

import numpy as np
import pandas as pd

from common.env_common import service_start


def infer_service(joins, completes, c):
    """joins, completes: theo thứ tự vào hàng. Trả về thời gian khám từng người (FIFO c bàn)."""
    free = [0.0] * c
    heapq.heapify(free)
    dur = np.empty(len(joins))
    for i, (j, e) in enumerate(zip(joins, completes)):
        st = service_start(max(j, heapq.heappop(free)))
        dur[i] = e - st
        heapq.heappush(free, e)
    return dur


def replay(joins, dur, c, cap=None):
    """Phát lại FIFO với c bàn; cap = sức chứa trạm (None = không giới hạn).
    Trả về (giờ vào trạm thực tế, giờ khám xong)."""
    n = len(joins)
    enter, done = np.empty(n), np.empty(n)
    free = [0.0] * c
    heapq.heapify(free)
    inside = []                         # heap giờ khám xong của người đang ở trong trạm
    for i in range(n):
        t = joins[i]
        if cap is not None:
            while inside and inside[0] <= t:
                heapq.heappop(inside)
            if len(inside) >= cap:      # trạm đầy -> vào khi có người ra (người ra sớm nhất)
                t = max(t, heapq.heappop(inside))
                while inside and inside[0] <= t:
                    heapq.heappop(inside)
        st = service_start(max(t, heapq.heappop(free)))
        e = st + dur[i]
        heapq.heappush(free, e)
        if cap is not None:
            heapq.heappush(inside, e)
        enter[i], done[i] = t, e
    return enter, done


def occupancy(enter, done, T):
    """Số người ở trạm tại các phút 0..T-1 (vào ≤ t < xong)."""
    grid = np.arange(T, dtype=float)
    return (np.searchsorted(np.sort(enter), grid, side="right")
            - np.searchsorted(np.sort(done), grid, side="right"))


def staff_of(cfg_json):
    d = json.load(open(cfg_json, encoding="utf-8"))
    return {k: int(v["staff"]) for k, v in d.items()}


def counterfactual_queue_log(event_log_csv, queue_log_csv, old_cfg_json, new_cfg_json, out_csv, cap_mult=2):
    """Đọc event log + queue log (để lấy khung thời gian / thứ tự cột) của 1 ngày, ghi queue log phản thực tế."""
    ev = pd.read_csv(event_log_csv)
    q = pd.read_csv(queue_log_csv)
    T = len(q)
    old, new = staff_of(old_cfg_json), staff_of(new_cfg_json)
    out = q.copy()
    for a in q.columns:
        if a == "Time":
            continue
        e = ev[ev.Activity == a]
        s = e[e.Lifecycle == "START"].set_index("CaseID").Timestamp
        f = e[e.Lifecycle == "COMPLETE"].set_index("CaseID").Timestamp
        s, f = s.align(f, join="inner")
        if len(s) == 0:
            continue
        order = np.argsort(s.values, kind="stable")
        joins, comps = s.values[order], f.values[order]
        dur = infer_service(joins, comps, old[a])
        cap = None if cap_mult is None else cap_mult * new[a]
        enter, done = replay(joins, dur, new[a], cap)
        out[a] = occupancy(enter, done, T)
    out.to_csv(out_csv, index=False)
    return out
