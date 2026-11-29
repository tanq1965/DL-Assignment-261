"""Dataset ACDC đọc theo splits/*.txt (mỗi dòng: đường dẫn ảnh rgb_anon tương đối so với root).

Nhãn: gt/<cond>/<split>/<seq>/<stem>_gt_labelTrainIds.png (đã là 19 trainId + 255).
Ảnh đọc bằng cv2 rồi đảo BGR->RGB (như base_dataset.py:51); trả ảnh [3,H,W] float32, nhãn [H,W] int64.

Phân biệt tên:
  GROUP_VALID_LIST = acdc_valid.txt   -> VALIDATION của nhóm (tách từ ACDC train), dùng bình thường.
  TEST_LISTS                          -> danh sách thuộc TẬP TEST (từ ACDC val chính thức).
  TEST_PATH_PARTS                     -> thư mục split bị coi là test trong đường dẫn ACDC.
"""
import logging
from functools import partial
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info

from src.data.acdc_listing import gt_path_for
from src.data.transforms import EvalTransform, TrainTransform

TRAIN_LIST = "acdc_train.txt"
GROUP_VALID_LIST = "acdc_valid.txt"      # validation của nhóm, KHÔNG phải test
TEST_LISTS = frozenset({"acdc_test_clean.txt"})  # tập con của ACDC val chính thức (test)
TEST_PATH_PARTS = frozenset({"val", "test"})     # so khớp chính xác từng phần tử đường dẫn

log = logging.getLogger("acdc_dataset")


class TestSetAccessError(PermissionError):
    """Nạp dữ liệu thuộc tập test khi allow_test=False."""

    __test__ = False  # không để pytest coi là lớp test


def _is_absolute(p):
    s = str(p)
    return Path(s).is_absolute() or PureWindowsPath(s).is_absolute()


def rel_parts(root, p):
    """Các phần tử của đường dẫn p TƯƠNG ĐỐI so với root (hỗ trợ cả '/' và '\\').

    p tương đối thì dùng thẳng; p tuyệt đối thì phải nằm trong root (relative_to), nếu không ValueError."""
    s = str(p)
    if _is_absolute(s):
        try:
            rel = PureWindowsPath(s).relative_to(PureWindowsPath(str(root)))
        except ValueError:
            try:
                rel = Path(s).relative_to(Path(root))
            except ValueError as e:
                raise ValueError(f"Đường dẫn nằm ngoài root: {p} (root={root})") from e
        return PureWindowsPath(rel).parts
    return PureWindowsPath(s).parts


def check_test_guard(root, list_name, rel_paths, allow_test=False):
    """Kiểm TỪNG đường dẫn (tương đối so với root) và tên list. Trả về True nếu thuộc test."""
    reasons = []
    if Path(list_name).name in TEST_LISTS:
        reasons.append(f"tên list {Path(list_name).name} thuộc TEST_LISTS")
    for p in rel_paths:
        hit = TEST_PATH_PARTS.intersection(rel_parts(root, p))
        if hit:
            reasons.append(f"{p}: có phần tử {sorted(hit)}")
            break
    if not reasons:
        return False
    if not allow_test:
        raise TestSetAccessError("Chặn nạp tập test (allow_test=False): " + "; ".join(reasons))
    log.warning("allow_test=True: đang nạp tập test (%s)", "; ".join(reasons))
    return True


def _imread(path, flag):
    buf = np.fromfile(str(path), dtype=np.uint8)  # tránh lỗi đường dẫn Unicode của cv2.imread trên Windows
    img = cv2.imdecode(buf, flag)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    return img


class ACDCDataset(Dataset):
    def __init__(self, root, list_path, data_cfg, mode="train", seed=42, allow_test=False, ignore_label=255):
        assert mode in ("train", "eval")
        self.root = Path(root)
        self.mode = mode
        self.ignore_label = ignore_label
        with open(list_path, encoding="utf-8") as f:
            self.rgb_paths = [l.strip() for l in f if l.strip()]
        self.is_test = check_test_guard(self.root, Path(list_path).name, self.rgb_paths, allow_test)
        self.rgb_paths = [p.replace("\\", "/") for p in self.rgb_paths]
        self.transform = TrainTransform(data_cfg, ignore_label) if mode == "train" else EvalTransform(data_cfg)
        self.reseed(seed)

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rgb_paths)

    def __getitem__(self, idx):
        rel = self.rgb_paths[idx]
        im = _imread(self.root / rel, cv2.IMREAD_COLOR)[:, :, ::-1].copy()  # BGR -> RGB
        lb = _imread(self.root / gt_path_for(rel), cv2.IMREAD_GRAYSCALE)
        assert im.shape[:2] == lb.shape[:2], rel
        return self.transform(im, lb, self.rng)


def _worker_init(seed, worker_id):
    info = get_worker_info()
    info.dataset.reseed(seed + 1 + worker_id)


def make_loader(dataset, batch_size, shuffle, seed, num_workers=0, **kw):
    """DataLoader tái lập: generator theo seed, worker_init_fn đặt lại RNG của dataset."""
    log.info("make_loader: seed=%d num_workers=%d batch_size=%d shuffle=%s (augmentation phụ thuộc num_workers)",
             seed, num_workers, batch_size, shuffle)
    g = torch.Generator()
    g.manual_seed(seed)
    dataset.reseed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=g,
                      num_workers=num_workers, worker_init_fn=partial(_worker_init, seed), **kw)
