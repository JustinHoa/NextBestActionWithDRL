"""Lab-first Greedy (baseline tự thêm, REVISION_NOTES D17).

Luật: nếu Blood Test / Urine Test đang hợp lệ (đã vào cụm cận lâm sàng mà chưa lấy mẫu) thì chọn trong 2 xét nghiệm
đó theo Greedy (chờ ước lượng ngắn nhất); ngược lại dùng Greedy của môi trường như bình thường.
Mục đích: tách tác dụng "lấy mẫu xét nghiệm sớm để kết quả có sẵn trước Conclusion" (lý do Fixed order mạnh, do thứ tự
chỉ số tình cờ đặt 2 xét nghiệm đầu cụm 2) khỏi tác dụng điều phối theo hàng đợi -> kiểm tra DQN có học hơn một luật đơn
giản hay không. Bọc quanh Greedy riêng của từng môi trường (giữ nguyên cách Greedy đó đọc state / hàng ưu tiên).
"""
import numpy as np

from common.env_common import LAB_RESULT_DELAYS

# mọi hoạt động có chờ kết quả (mặc định: máu, nước tiểu; V2 thêm X-ray)
LAB_ACTIONS = tuple(sorted(LAB_RESULT_DELAYS))


class LabFirstGreedyAgent:
    def __init__(self, greedy):
        self.greedy = greedy
        self.state_size, self.action_size = greedy.state_size, greedy.action_size

    def act(self, state, mask, eps: float = 0.0) -> int:
        mask = np.asarray(mask, dtype=np.float32)
        lab = [a for a in LAB_ACTIONS if a < len(mask) and mask[a] > 0.5]
        if lab:
            m = np.zeros_like(mask)
            m[lab] = 1.0
            return self.greedy.act(state, m, eps)
        return self.greedy.act(state, mask, eps)

    def save(self, filename: str) -> None:
        self.greedy.save(filename)

    def load(self, filename: str) -> None:
        self.greedy.load(filename)
