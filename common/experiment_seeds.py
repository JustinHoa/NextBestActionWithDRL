"""Seed cố định cho toàn bộ thí nghiệm (R2-5, R2-8). KHÔNG sửa tay khi chạy — mọi lô đọc từ đây.

Các nhóm seed tách rời nhau hoàn toàn (kiểm tra bằng assert bên dưới):
  TEST_SEEDS            20 ngày test, chỉ dùng MỘT lần để báo cáo kết quả cuối (Table 4–6)
  VALIDATION_SEEDS      5 ngày chọn checkpoint / generation / ứng viên baseline
  (D48, 2026-12-02, chốt TRƯỚC lô chính thức: 3 -> 5 ngày validation để giảm winner's curse khi chọn checkpoint;
   10 -> 20 ngày test để tăng lực kiểm định cặp. 3 / 10 ngày đầu giữ nguyên seed cũ; các lô tinh chỉnh trước đây
   ghi seed đã dùng trong config.json của từng lần chạy.)
  BASELINE_LOG_SEEDS    20 ngày log Random để baseline học từ log (FORLAPS, LTA, NBA, Hundogan, Soliman)
  TRAIN_SEEDS           seed huấn luyện (khởi tạo mạng, replay, ε)
  datagen_seed(...)     seed sinh dữ liệu cho từng generation của một lần chạy
  train_day_seed(...)   seed của từng NGÀY mô phỏng dùng để huấn luyện vòng kín (D23)
"""

TEST_SEEDS = list(range(900_001, 900_021))
VALIDATION_SEEDS = list(range(800_001, 800_006))
BASELINE_LOG_SEEDS = list(range(700_001, 700_021))
TRAIN_SEEDS = [1, 2, 3, 4, 5]


def datagen_seed(train_seed: int, gen_id: int) -> int:
    """Seed kịch bản để sinh queue log cho generation `gen_id` (gen 0 = Random) của lần chạy `train_seed`."""
    if not (1 <= train_seed <= 99 and 0 <= gen_id <= 99):
        raise ValueError("train_seed in 1..99, gen_id in 0..99")
    return 100_000 + train_seed * 100 + gen_id


def train_day_seed(train_seed: int, day: int) -> int:
    """Seed kịch bản của ngày huấn luyện thứ `day` (0-based) trong huấn luyện vòng kín của lần chạy `train_seed`."""
    if not (1 <= train_seed <= 99 and 0 <= day < 100_000):
        raise ValueError("train_seed in 1..99, day in 0..99999")
    return 10_000_000 + train_seed * 100_000 + day


def demo_day_seed(day: int) -> int:
    """Seed ngày mô phỏng CHUYÊN GIA cho DQfD (D35 phương án 3) — dùng chung mọi seed train (chuyên gia tất định)."""
    if not 0 <= day < 100_000:
        raise ValueError("day in 0..99999")
    return 30_000_000 + day


def adapt30_day_seed(seq: int, day: int) -> int:
    """D63: seed ngày `day` (0..99) của chuỗi 30 ngày test thứ `seq` (1..99) trong kịch bản đổi nhân sự.
    seq 0 = chuỗi dev đã dùng khi thiết kế (datagen_seed(50, day)) — không dùng để báo cáo."""
    if seq == 0:
        return datagen_seed(50, day)
    if not (1 <= seq <= 99 and 0 <= day <= 99):
        raise ValueError("seq in 1..99, day in 0..99")
    return 50_000_000 + seq * 1000 + day


_all_datagen = {datagen_seed(s, g) for s in range(1, 100) for g in range(100)}
_TRAIN_DAY_RANGE = range(train_day_seed(1, 0), train_day_seed(99, 99_999) + 1)
_groups = [set(TEST_SEEDS), set(VALIDATION_SEEDS), set(BASELINE_LOG_SEEDS), _all_datagen]
assert all(x not in _TRAIN_DAY_RANGE for g in _groups for x in g), "train-day seeds overlap"
_DEMO_RANGE = range(demo_day_seed(0), demo_day_seed(99_999) + 1)
assert all(x not in _DEMO_RANGE for g in _groups for x in g) and _DEMO_RANGE.start > _TRAIN_DAY_RANGE.stop, \
    "demo-day seeds overlap"
_ADAPT = {adapt30_day_seed(q, d) for q in range(1, 100) for d in range(100)}
assert all(not (_ADAPT & g) for g in _groups) and min(_ADAPT) > _DEMO_RANGE.stop, "adapt30 seeds overlap"
assert all(not (a & b) for i, a in enumerate(_groups) for b in _groups[i + 1:]), "seed groups overlap"
