"""D23 — huấn luyện vòng kín trong simulator (7 môi trường; mở rộng sang 6 môi trường hàng đợi ngày 2026-12-01).

Một episode huấn luyện = 1 BỆNH NHÂN như cũ, nhưng bệnh nhân đi trong simulator thật: mỗi ngày mô phỏng (seed riêng
`train_day_seed`), cả `num_patients` bệnh nhân dùng chung policy hiện tại (ε-greedy) -> lựa chọn của người này làm
hàng đợi dài ra với người khác (khắc phục env vòng hở dùng queue log cố định, R2-3). Một policy dùng chung, không phối
hợp giữa bệnh nhân -> KHÔNG phải multi-agent RL.

Mẫu học của một bệnh nhân (chỉ tại các quyết định trong cụm 1 / cụm 2 — các bước bắt buộc không có lựa chọn):
  quyết định k ở thời điểm t_k, state s_k, hành động a_k  ->  r_k = −(t_{k+1} − t_k) / TIME_REWARD_SCALE
  t_{k+1} = lúc quyết định kế tiếp của CHÍNH bệnh nhân đó, hoặc lúc xong Conclusion (gồm chờ kết quả XN) -> done = 1
  => tổng reward = −(thời gian từ quyết định đầu tới khi xong) / TIME_REWARD_SCALE.
Các mẫu của một bệnh nhân được đưa vào replay ĐÚNG THỨ TỰ khi bệnh nhân xong (giữ n-step return không trộn bệnh nhân).
ε giảm sau MỖI bệnh nhân xong, checkpoint sau mỗi `ckpt_every` bệnh nhân -> cùng lịch Table 3 tính theo bệnh nhân.
"""
import time
from collections import deque

import numpy as np
import torch

from common.env import TIME_REWARD_SCALE

REPLAY_CAP_IBR = 600_000   # D35 phương án 2: đủ chứa toàn bộ mẫu của mọi generation (~35 000 BN × ~14 quyết định)

# D50 — ablation KHÔNG masking (PenaltyDQN, Fig. 4–5): agent chọn hành động không áp mask, target không áp mask; hành
# động sai luật -> mẫu (s, a_sai, −PENALTY_C, s, chưa xong), chọn lại; sai PENALTY_RETRIES lần liên tiếp -> hành động hợp
# lệ ngẫu nhiên (đếm). PENALTY_C theo đơn vị reward (phút / TIME_REWARD_SCALE): 10 = 100 phút, lớn hơn mọi chi phí
# thời gian hợp lý của một bước.
PENALTY_C = 10.0
PENALTY_RETRIES = 5


class UnmaskedPolicy:
    """Đánh giá policy học KHÔNG masking: đề xuất = argmax Q trên MỌI hành động; nếu sai luật -> đếm vi phạm rồi thay
    bằng hành động hợp lệ có Q cao nhất (tất định). invalid_rate = vi phạm / số quyết định."""

    def __init__(self, agent):
        self.agent = agent
        self.state_size, self.action_size = agent.state_size, agent.action_size
        self.decisions = self.invalid = 0

    def act(self, state, mask, eps=0.0):
        mask = np.asarray(mask, dtype=np.float32)
        a = int(self.agent.act(state, np.ones_like(mask), 0.0))
        self.decisions += 1
        if mask[a] > 0.5:
            return a
        self.invalid += 1
        return int(self.agent.act(state, mask, 0.0))

    @property
    def invalid_rate(self):
        return self.invalid / self.decisions if self.decisions else 0.0


def enlarge_replay(agent, capacity=REPLAY_CAP_IBR):
    """Nới dung lượng replay buffer (giữ nguyên nội dung) để gộp dữ liệu của mọi generation."""
    mem = agent.memory
    base = mem.base_buffer if hasattr(mem, "base_buffer") else mem
    base.memory = deque(base.memory, maxlen=capacity)
    if hasattr(base, "priorities"):
        base.priorities = deque(base.priorities, maxlen=capacity)


class HeuristicBehavior:
    """Chuyên gia điều khiển (DQfD, phương án 3): một heuristic tất định, ví dụ FixedOrder ("quy trình hiện tại")."""

    def __init__(self, agent):
        self.agent, self.eps = agent, 0.0

    def set_day(self, day_seed):
        pass

    def act(self, state, mask):
        return int(self.agent.act(state, mask, 0.0))


class FrozenBehavior:
    """Policy ĐIỀU KHIỂN bệnh nhân trong một generation của phương án 2 (phản ứng tốt nhất lặp): "random" hoặc mạng
    Q đã đóng băng (greedy theo mask) + ε. Dùng RNG RIÊNG (đặt lại theo từng ngày) và không gọi RNG toàn cục ->
    dữ liệu thu được chỉ phụ thuộc (policy, ngày, ε) nên tái tạo được giống hệt khi chạy tiếp sau ngắt."""

    def __init__(self, policy, eps):
        self.policy, self.eps = policy, float(eps)
        self.rng = np.random.default_rng(0)
        if policy != "random":
            policy.qnetwork_local.eval()

    def set_day(self, day_seed):
        self.rng = np.random.default_rng(int(day_seed) + 7_777_777)

    def act(self, state, mask):
        valid = np.where(mask > 0.5)[0]
        if self.policy == "random" or self.rng.random() < self.eps:
            return int(self.rng.choice(valid))
        net = self.policy.qnetwork_local
        with torch.no_grad():
            q = net(torch.from_numpy(state).float().unsqueeze(0).to(next(net.parameters()).device)).cpu().numpy()[0]
        return int(np.argmax(q + (mask - 1.0) * 1e9))


class ClosedLoopLearner:
    """Bọc agent DQN: chọn hành động ε-greedy trong simulator, ghi mẫu theo từng bệnh nhân, học khi bệnh nhân xong."""

    def __init__(self, agent, sched, use_eps, budget, ckpt_every, on_ckpt_due, behavior=None, learn=True,
                 masking=True):
        """behavior=None: agent đang học tự điều khiển (C4). behavior=FrozenBehavior: policy cố định điều khiển, agent
        học off-policy (phương án 2). learn=False: chỉ đưa mẫu vào replay, không cập nhật mạng (tái tạo dữ liệu).
        masking=False (D50): chọn hành động và target không áp mask, hành động sai luật bị phạt (PENALTY_C)."""
        self.agent = agent
        self.behavior, self.learn, self.masking = behavior, learn, masking
        assert masking or behavior is None, "không-masking chỉ dùng khi agent tự điều khiển"
        self.decisions = self.invalid = self.fallbacks = 0
        self.state_size, self.action_size = agent.state_size, agent.action_size
        self.state_mode = getattr(agent, "state_mode", "base")   # simulator đọc để chèn đặc trưng mean-field
        self.eps = sched["eps_start"]
        self.eps_end, self.eps_decay = sched["eps_end"], sched["eps_decay"]
        self.use_eps = use_eps
        self.budget, self.ckpt_every, self.on_ckpt_due = budget, ckpt_every, on_ckpt_due
        self.done_patients = 0
        self._pid, self._now = None, None
        self._pending = {}            # pid -> (state, action, t, mask)
        self._traj = {}               # pid -> [(s, a, r, s2, done, mask2)]
        self.rows, self.losses = [], []

    @property
    def learning(self):
        return self.done_patients < self.budget

    # ---- hook của simulator ----
    def observe_patient(self, pid, now):
        self._pid, self._now = pid, now

    def act(self, state, mask, eps=0.0):
        state = np.asarray(state, dtype=np.float32)
        mask = np.asarray(mask, dtype=np.float32)
        eps = self.eps if (self.use_eps and self.learning) else 0.0
        bad = []                                   # D50: các hành động sai luật đã thử ở state này (không masking)
        if self.behavior is not None:
            a = self.behavior.act(state, mask)
        elif self.masking:
            a = int(self.agent.act(state, mask, eps))
        else:
            ones = np.ones_like(mask)
            for _ in range(PENALTY_RETRIES):
                a = int(self.agent.act(state, ones, eps))
                if mask[a] > 0.5:
                    break
                bad.append(a)
            else:
                a = int(np.random.choice(np.where(mask > 0.5)[0]))
                self.fallbacks += 1
            self.invalid += len(bad)
        self.decisions += 1
        m_next = mask if self.masking else np.ones_like(mask)    # không masking: target max trên mọi hành động
        if self.learning:
            pid, now = self._pid, self._now
            prev = self._pending.get(pid)
            tr = self._traj.setdefault(pid, [])
            if prev is not None:
                s0, a0, t0, _ = prev
                tr.append((s0, a0, -(now - t0) / TIME_REWARD_SCALE, state, False, m_next))
            for b in bad:
                tr.append((state, b, -PENALTY_C, state, False, m_next))
            self._pending[pid] = (state, a, now, m_next)
        return a

    def on_patient_done(self, pid, now):
        prev = self._pending.pop(pid, None)
        traj = self._traj.pop(pid, [])
        if prev is None or not self.learning:
            return
        s0, a0, t0, m0 = prev
        traj.append((s0, a0, -(now - t0) / TIME_REWARD_SCALE, s0, True, np.ones_like(m0)))
        ls = []
        for (s, a, r, s2, d, m2) in traj:
            if not self.learn:
                self.agent.memory.add(s, a, r, s2, d, m2)
                continue
            loss = self.agent.step(s, a, r, s2, d, m2)
            if loss is not None:
                ls.append(float(loss))
        self.losses.extend(ls)
        self.done_patients += 1
        eps_now = self.behavior.eps if self.behavior is not None else self.eps
        self.rows.append([self.done_patients, f"{sum(x[2] for x in traj):.4f}", f"{eps_now:.5f}",
                          f"{np.mean(ls):.5f}" if ls else ""])
        if self.use_eps:
            self.eps = max(self.eps_end, self.eps * self.eps_decay)
        if self.learn and (self.done_patients % self.ckpt_every == 0 or self.done_patients == self.budget):
            self.on_ckpt_due(self.done_patients)


def train_generation_closed(agent, sched, num_patients, day_seeds, ckpt_every, ckpt_dir, log_path, on_ckpt,
                            use_eps=True, verbose=True, env_key="unlimited", behavior=None, learn=True, masking=True):
    """Chạy các ngày mô phỏng (seed lấy lần lượt từ `day_seeds`) tới khi đủ `sched['episodes']` bệnh nhân học.

    Checkpoint được LƯU ngay khi tới mốc (giữa ngày) và ĐÁNH GIÁ sau khi ngày đó kết thúc.
    Trả về số ngày đã dùng."""
    import os
    from common import registry as R
    from common.pipeline import _append_csv
    run_simulation = R._load(R.get_spec(env_key).sim_path)   # simulator của đúng môi trường (D23 mở rộng)

    for pg in agent.optimizer.param_groups:
        pg["lr"] = sched["lr"]
    due = []

    def save_ckpt(n):
        path = os.path.join(ckpt_dir, f"gen{sched['gen']}_ep{n}.pth")
        agent.save(path)
        due.append((n, path))

    learner = ClosedLoopLearner(agent, sched, use_eps, sched["episodes"], ckpt_every, save_ckpt, behavior, learn,
                                masking)
    days, t0 = 0, time.time()
    while learner.learning:
        if behavior is not None:
            behavior.set_day(day_seeds(days))
        n0 = (learner.decisions, learner.invalid, learner.fallbacks)
        d = run_simulation(num_patients=num_patients, agent=learner, seed=day_seeds(days), save_logs=False,
                           return_details=True, verbose=False)
        days += 1
        if learn:
            _append_csv(log_path, ["episode", "score", "eps", "mean_loss"], learner.rows)
            if not masking:     # D50: vi phạm luật theo từng ngày huấn luyện (đường học của Fig. 4)
                _append_csv(log_path.replace(".csv", "_invalid.csv"),
                            ["day", "patients_done", "decisions", "invalid", "fallbacks", "invalid_per_decision"],
                            [[days, learner.done_patients, learner.decisions - n0[0], learner.invalid - n0[1],
                              learner.fallbacks - n0[2],
                              f"{(learner.invalid - n0[1]) / max(1, learner.decisions - n0[0]):.5f}"]])
        if verbose and (due or (not learn and not learner.learning)):
            print(f"    ngày {days} | {learner.done_patients}/{sched['episodes']} bệnh nhân | LoS ngày train "
                  f"{d['avg_time']:.1f} | reward TB 100 BN {np.mean([float(r[1]) for r in learner.rows[-100:]] or [0]):.2f}"
                  f" | eps {learner.eps:.3f} | {(time.time() - t0) / 60:.1f} phút")
        learner.rows = []
        for n, path in due:
            on_ckpt(n, path)
        due.clear()
    return days
