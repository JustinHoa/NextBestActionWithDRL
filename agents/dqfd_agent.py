"""DQfD: Deep Q-learning from Demonstrations (Hester et al., AAAI 2018), chuyển thể cho bài toán — D35 phương án 3,
tổng quát cho cả 6 biến thể DQN (D48).

Giống bài gốc:
  * học trước (pre-training) CHỈ trên dữ liệu chuyên gia, rồi tương tác với môi trường;
  * loss = TD + λ_E · J_E + L2, với J_E(Q) = max_a [Q(s,a) + l(a_E,a)] − Q(s,a_E), l = MARGIN nếu a ≠ a_E, 0 nếu a = a_E
    (large-margin supervised loss), chỉ áp cho mẫu chuyên gia; L2 qua weight_decay của Adam;
  * dữ liệu chuyên gia được GIỮ VĨNH VIỄN (bộ nhớ riêng, không bị ghi đè) và trộn vào mọi batch khi tương tác.
Khác bài gốc (ghi rõ trong paper):
  * TD theo đúng biến thể (n-step nếu biến thể dùng n-step; không cộng thêm 1-step TD riêng);
  * trộn dữ liệu chuyên gia theo TỈ LỆ CỐ ĐỊNH (DEMO_RATIO của batch), bộ nhớ chuyên gia lấy mẫu đều — kể cả với biến
    thể PER (PER chỉ áp cho phần mẫu của agent; mẫu chuyên gia trọng số 1, không cập nhật độ ưu tiên);
  * max trong J_E lấy trên mọi hành động (bộ nhớ chỉ lưu mask của state kế tiếp) — hành động không hợp lệ chỉ bị kéo
    xuống thấp hơn hành động chuyên gia, không ảnh hưởng lựa chọn vì luôn bị mask khi chọn hành động.

Cách dùng: make_dqfd_agent(env_key, algo, seed) lấy CHÍNH agent của biến thể/môi trường đó (registry.make_agent) rồi gắn
phần DQfD (mixin) -> mạng giống hệt biến thể, file trọng số nạp được bằng make_agent(env_key, algo) khi đánh giá.
Theo biến thể: target Double DQN cho DDQN / Dueling / Rainbow, max-target cho DQN / PerDQN / MultiStepDQN; Noisy Nets
(Rainbow) reset nhiễu trước mỗi lần cập nhật như agent gốc.
"""
import torch
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_

from agents.ddqn_agent import DDQNAgent
from agents.rainbow_agent import RainbowAgent
from common.buffers import MultiStepBuffer, PrioritizedReplayBuffer, ReplayBuffer

MARGIN = 0.8              # bài gốc
LAMBDA_E = 1.0            # trọng số loss bắt chước (bài gốc λ2 = 1)
L2 = 1e-5                 # bài gốc
DEMO_RATIO = 0.25         # tỉ lệ mẫu chuyên gia trong mỗi batch khi tương tác
PRETRAIN_STEPS = 20_000   # số bước cập nhật học trước
DEMO_DAYS = 20            # số ngày mô phỏng chuyên gia
DEMO_CAP = 1_000_000


class DQfDMixin:
    """Phần DQfD gắn lên một agent DQN bất kỳ (BaseAgent): bộ nhớ chuyên gia, học trước, loss TD + margin."""

    def _dqfd_setup(self, seed, lr):
        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=lr, weight_decay=L2)
        self.n_demo = int(round(self.batch_size * DEMO_RATIO))
        self.n_agent = self.batch_size - self.n_demo
        base = self.memory.base_buffer if hasattr(self.memory, "base_buffer") else self.memory
        base.batch_size = self.n_agent
        self.uses_per = isinstance(base, PrioritizedReplayBuffer)   # ReplayBuffer thường cũng có update_priorities (rỗng)
        self.double_q = isinstance(self, (DDQNAgent, RainbowAgent))
        demo_base = ReplayBuffer(DEMO_CAP, self.n_demo, seed)
        self.demo = MultiStepBuffer(demo_base, n_step=self.n_step, gamma=self.gamma) if self.n_step > 1 else demo_base
        self.last_losses = {}

    # ---- loss ----
    def margin_loss(self, states, expert_actions):
        q = self.qnetwork_local(states)
        margins = torch.full_like(q, MARGIN)
        margins.scatter_(1, expert_actions, 0.0)
        return ((q + margins).max(dim=1, keepdim=True)[0] - q.gather(1, expert_actions)).mean()

    def _td_errors(self, states, actions, rewards, next_states, dones, next_masks, gamma):
        with torch.no_grad():
            if self.double_q:
                best = (self.qnetwork_local(next_states) + (next_masks - 1.0) * 1e9).argmax(1).unsqueeze(1)
                q_next = self.qnetwork_target(next_states).gather(1, best)
            else:
                q_next = (self.qnetwork_target(next_states) + (next_masks - 1.0) * 1e9).max(dim=1, keepdim=True)[0]
            q_targets = rewards + gamma * q_next * (1 - dones)
        return q_targets - self.qnetwork_local(states).gather(1, actions)

    def _reset_noise(self):
        for net in (self.qnetwork_local, self.qnetwork_target):
            if hasattr(net, "reset_noise"):
                net.reset_noise()

    def _update(self, loss):
        self.optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(self.qnetwork_local.parameters(), 1.0)
        self.optimizer.step()
        self.soft_update(self.qnetwork_local, self.qnetwork_target, self.tau)

    # ---- học trước: chỉ dữ liệu chuyên gia ----
    def pretrain(self, steps=PRETRAIN_STEPS):
        base = self.demo.base_buffer if hasattr(self.demo, "base_buffer") else self.demo
        bs0, base.batch_size = base.batch_size, self.batch_size
        hist = []
        try:
            for i in range(steps):
                self._reset_noise()
                exp = self.demo.sample()
                td = self._td_errors(*exp[:6], self.gamma ** self.n_step).pow(2).mean()
                je = self.margin_loss(exp[0], exp[1])
                self._update(td + LAMBDA_E * je)
                if i % 1000 == 0 or i == steps - 1:
                    hist.append((i, td.item(), je.item()))
        finally:
            base.batch_size = bs0
        return hist

    # ---- tương tác: batch = phần agent + phần chuyên gia (giữ vĩnh viễn) ----
    def step(self, state, action, reward, next_state, done, next_mask):
        self.memory.add(state, action, reward, next_state, done, next_mask)
        self.t_step = (self.t_step + 1) % self.update_every
        if self.t_step == 0 and len(self.memory) >= self.n_agent and len(self.demo) >= self.n_demo:
            self._reset_noise()
            ea, ed = self.memory.sample(), self.demo.sample()
            cat = [torch.cat([x, y]) for x, y in zip(ea[:6], ed[:6])]
            td_err = self._td_errors(*cat, self.gamma ** self.n_step)
            if self.uses_per:
                w = torch.cat([ea[6], torch.ones_like(ed[2])])
                td = (w * td_err.pow(2)).mean()
            else:
                td = td_err.pow(2).mean()
            je = self.margin_loss(ed[0], ed[1])
            loss = td + LAMBDA_E * je
            self._update(loss)
            if self.uses_per:
                self.memory.update_priorities(ea[7], td_err[:len(ea[0])].detach().abs().cpu().numpy())
            self.last_losses = {"td": td.item(), "margin": je.item()}
            return loss.item()
        return None


def make_dqfd_agent(env_key, algo, seed=0, lr=1e-4):
    """Agent DQfD của biến thể `algo` ở môi trường `env_key` (mạng/học giống hệt biến thể + phần DQfD)."""
    from common import registry as R
    assert algo in R.LEARNING_ALGOS, algo
    ag = R.make_agent(env_key, algo, seed=seed)
    ag.__class__ = type(f"DQfD{type(ag).__name__}", (DQfDMixin, type(ag)), {})
    ag._dqfd_setup(seed, lr)
    return ag
