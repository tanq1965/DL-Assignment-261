"""Huấn luyện B2/B3 (KHUNG RỖNG, pha 1)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _todo(*a, **k):
    raise NotImplementedError("chưa viết (pha 2)")


build_dataset = _todo     # (root, list_path, data_cfg, mode, seed) -> ACDCDataset, lỗi rõ khi thiếu dữ liệu
runtime_versions = _todo  # () -> dict phiên bản nạp lúc chạy (torch, numpy, cv2, ...)
overfit_batch_indices = _todo  # (n_images, batch_size, seed) -> danh sách chỉ số cố định


def main():
    _todo()


if __name__ == "__main__":
    main()
