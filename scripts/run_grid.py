"""Chạy lưới B2/B3 (KHUNG RỖNG, pha 1)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _todo(*a, **k):
    raise NotImplementedError("chưa viết (pha 2)")


grid_runs = _todo         # (grid_cfg, mode) -> danh sách (method, lr, seed) theo thứ tự cố định
choose_lr = _todo         # ({lr: miou}, tie=0.001) -> lr (hoà trong tie: LR nhỏ hơn)
run_status = _todo        # (out_dir, run_id) -> "done" | "resume" | "new"
phase2_runs = _todo       # (grid_cfg, out_dir, method, log) -> danh sách (method, lr, seed) của pha 2 (D-025)
summarize = _todo         # (out_dir, method, lrs, seeds, tie) -> trung bình/std (ddof=1) theo LR, LR chọn, run thiếu
check_same_machine = _todo  # (out_dir, method, gpu_name) -> lỗi nếu seed khác của cùng phương pháp chạy máy khác


def main():
    _todo()


if __name__ == "__main__":
    main()
