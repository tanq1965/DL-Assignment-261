"""Cityscapes val (500 ảnh) cho kiểm tra B0 và đánh giá giữ chất lượng điều kiện bình thường.

Đường dẫn trong list: leftImg8bit/val/<city>/<x>_leftImg8bit.png (tương đối so với cityscapes_root);
nhãn: gtFine/val/<city>/<x>_gtFine_labelIds.png, ánh xạ labelId -> trainId bằng src/data/cityscapes_labels.py.
Đọc ảnh như ACDCDataset (cv2, BGR -> RGB), cùng EvalTransform (chỉ ToTensor). Ảnh [3,H,W] float32, nhãn [H,W] int64.

Guard riêng (KHÔNG dùng guard ACDC, vì guard đó chặn thư mục 'val'): chỉ nhận đường dẫn tương đối bắt đầu
bằng leftImg8bit/val/ và kết thúc _leftImg8bit.png; chặn Cityscapes train/test, đường dẫn tuyệt đối, '..'.
"""
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import torch
from torch.utils.data import Dataset
import cv2

from src.data.acdc_dataset import _imread
from src.data.cityscapes_labels import build_lut
from src.data.transforms import EvalTransform

IMG_PREFIX = ("leftImg8bit", "val")
IMG_SUFFIX = "_leftImg8bit.png"
GT_SUFFIX = "_gtFine_labelIds.png"


class CityscapesPathError(ValueError):
    pass


def check_cityscapes_val_path(rel):
    s = str(rel).replace("\\", "/")
    if PurePosixPath(s).is_absolute() or PureWindowsPath(str(rel)).is_absolute():
        raise CityscapesPathError(f"đường dẫn tuyệt đối không được phép: {rel}")
    parts = PurePosixPath(s).parts
    if ".." in parts:
        raise CityscapesPathError(f"'..' không được phép: {rel}")
    if len(parts) != 4 or tuple(parts[:2]) != IMG_PREFIX or not parts[-1].endswith(IMG_SUFFIX):
        raise CityscapesPathError(f"chỉ nhận leftImg8bit/val/<city>/*{IMG_SUFFIX}: {rel}")
    return s


def gt_path_for_cityscapes(rel):
    _, _, city, name = PurePosixPath(rel).parts
    return f"gtFine/val/{city}/{name[: -len(IMG_SUFFIX)]}{GT_SUFFIX}"


class CityscapesVal(Dataset):
    """__getitem__ -> (ảnh, nhãn trainId, histogram 256 giá trị nhãn THÔ trước ánh xạ [int64])."""

    def __init__(self, root, list_path, data_cfg, ignore_label=255):
        self.root = Path(root)
        with open(list_path, encoding="utf-8") as f:
            self.rgb_paths = [check_cityscapes_val_path(l.strip()) for l in f if l.strip()]
        self.lut = build_lut(ignore_label)
        self.transform = EvalTransform(data_cfg)

    def reseed(self, seed):  # tương thích make_loader; eval không có ngẫu nhiên
        pass

    def __len__(self):
        return len(self.rgb_paths)

    def __getitem__(self, idx):
        rel = self.rgb_paths[idx]
        im = _imread(self.root / rel, cv2.IMREAD_COLOR)[:, :, ::-1].copy()  # BGR -> RGB
        raw = _imread(self.root / gt_path_for_cityscapes(rel), cv2.IMREAD_GRAYSCALE)
        assert im.shape[:2] == raw.shape[:2], rel
        hist = torch.from_numpy(np.bincount(raw.ravel(), minlength=256).astype(np.int64))
        x, y = self.transform(im, self.lut[raw], None)
        return x, y, hist
