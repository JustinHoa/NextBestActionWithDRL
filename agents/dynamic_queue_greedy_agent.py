from agents.greedy_agent import GreedyAgent


class DynamicQueueGreedyAgent(GreedyAgent):
    """
    Greedy Agent for Dynamic Queue (R2-6): chọn hoạt động hợp lệ có thời gian chờ ước lượng nhỏ nhất,
    đọc từ state (state[23:44]) — giống GreedyAgent của các môi trường khác.
    (Bản cũ dùng bảng "thời gian" cố định 0:5, 1:10, ... nên thực chất luôn chọn chỉ số nhỏ nhất.)
    """

    def __init__(self, state_size, action_size, seed=0):
        super().__init__(state_size, action_size, seed)
