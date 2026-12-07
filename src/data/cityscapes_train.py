"""Cityscapes train (2975 ảnh, có nhãn) cho method P3 (Person B): finetune/augment trên domain NGUỒN
(Cityscapes) thay vì ACDC — xem src/data/p3/.

Đường dẫn trong list: leftImg8bit/train/<city>/<x>_leftImg8bit.png (tương đối so với cityscapes_root);
nhãn: gtFine/train/<city>/<x>_gtFine_labelIds.png, ánh xạ labelId -> trainId bằng src/data/cityscapes_labels.py.
Đọc ảnh như ACDCDataset/CityscapesVal (cv2, BGR -> RGB). mode="train" dùng TrainTransform (crop/flip/
color-jitter của A, src/data/transforms.py); mode="eval" dùng EvalTransform (không crop/resize). Ảnh
[3,H,W] float32, nhãn [H,W] int64 — không trả thêm histogram như CityscapesVal (không cần cho train).

Guard riêng (không dùng guard ACDC/CityscapesVal, vốn chặn đúng thư mục 'train'): chỉ nhận đường dẫn
tương đối bắt đầu bằng leftImg8bit/train/ và kết thúc _leftImg8bit.png; chặn val/test, đường dẫn tuyệt
đối, '..'.
"""
from pathlib import Path, PurePosixPath, PureWindowsPath

import cv2
import numpy as np
from torch.utils.data import Dataset

from src.data.acdc_dataset import _imread
from src.data.cityscapes_labels import build_lut
from src.data.transforms import EvalTransform, TrainTransform

IMG_PREFIX = ("leftImg8bit", "train")
IMG_SUFFIX = "_leftImg8bit.png"
GT_SUFFIX = "_gtFine_labelIds.png"


class CityscapesPathError(ValueError):
    pass


def check_cityscapes_train_path(rel):
    s = str(rel).replace("\\", "/")
    if PurePosixPath(s).is_absolute() or PureWindowsPath(str(rel)).is_absolute():
        raise CityscapesPathError(f"đường dẫn tuyệt đối không được phép: {rel}")
    parts = PurePosixPath(s).parts
    if ".." in parts:
        raise CityscapesPathError(f"'..' không được phép: {rel}")
    if len(parts) != 4 or tuple(parts[:2]) != IMG_PREFIX or not parts[-1].endswith(IMG_SUFFIX):
        raise CityscapesPathError(f"chỉ nhận leftImg8bit/train/<city>/*{IMG_SUFFIX}: {rel}")
    return s


def gt_path_for_cityscapes_train(rel):
    _, _, city, name = PurePosixPath(rel).parts
    return f"gtFine/train/{city}/{name[: -len(IMG_SUFFIX)]}{GT_SUFFIX}"


class CityscapesTrain(Dataset):
    """__getitem__ -> (ảnh, nhãn trainId). Không trả histogram (khác CityscapesVal), vì chỉ dùng để train."""

    def __init__(self, root, list_path, data_cfg, mode="train", seed=42, ignore_label=255):
        assert mode in ("train", "eval")
        self.root = Path(root)
        self.mode = mode
        with open(list_path, encoding="utf-8") as f:
            self.rgb_paths = [check_cityscapes_train_path(l.strip()) for l in f if l.strip()]
        self.lut = build_lut(ignore_label)
        self.transform = TrainTransform(data_cfg, ignore_label) if mode == "train" else EvalTransform(data_cfg)
        self.reseed(seed)

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rgb_paths)

    def __getitem__(self, idx):
        rel = self.rgb_paths[idx]
        im = _imread(self.root / rel, cv2.IMREAD_COLOR)[:, :, ::-1].copy()  # BGR -> RGB
        raw = _imread(self.root / gt_path_for_cityscapes_train(rel), cv2.IMREAD_GRAYSCALE)
        assert im.shape[:2] == raw.shape[:2], rel
        return self.transform(im, self.lut[raw], self.rng)
