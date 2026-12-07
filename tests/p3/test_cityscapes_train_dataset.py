import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.data.cityscapes_train import (CityscapesPathError, CityscapesTrain, check_cityscapes_train_path,
                                        gt_path_for_cityscapes_train)
from src.engine.config import load_config, load_paths

ROOT = Path(__file__).resolve().parents[2]
CFG = load_config(ROOT / "configs" / "base.yaml")
SPLIT = ROOT / "splits" / "cityscapes_train.txt"
sys.path.insert(0, str(ROOT / "scripts"))


# (a) 2975 ảnh, mỗi ảnh một nhãn, split sinh lại giống hệt từ data_lists
def test_split_2975_images_one_label_each():
    imgs = [l for l in SPLIT.read_text(encoding="utf-8").splitlines() if l]
    assert len(imgs) == 2975 and len(set(imgs)) == 2975 and imgs == sorted(imgs)
    gts = [l.strip() for l in (ROOT / "data_lists" / "gtFine_trainvaltest.txt").read_text(encoding="utf-8").splitlines()]
    train_gts = [g for g in gts if g.startswith("gtFine/train/") and g.endswith("_gtFine_labelIds.png")]
    assert len(train_gts) == 2975
    mapped = [gt_path_for_cityscapes_train(p) for p in imgs]
    assert sorted(mapped) == sorted(train_gts) and len(set(mapped)) == 2975
    for p in imgs:
        check_cityscapes_train_path(p)


def test_split_regenerates_identically():
    import make_cityscapes_train_list as m
    imgs = m.from_listing(ROOT / "data_lists" / "leftImg8bit_trainvaltest.txt", ROOT / "data_lists" / "gtFine_trainvaltest.txt")
    assert "\n".join(imgs) + "\n" == SPLIT.read_text(encoding="utf-8")


def test_split_on_disk_if_available():
    try:
        root = Path(load_paths("local")["cityscapes_root"])
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"không đọc được cityscapes_root: {e}")
    if not (root / "leftImg8bit" / "train").is_dir():
        pytest.skip(f"không có dữ liệu Cityscapes train ở {root} (chỉ có trên máy đã tải)")
    imgs = [l for l in SPLIT.read_text(encoding="utf-8").splitlines() if l]
    disk = sorted(p.relative_to(root).as_posix() for p in (root / "leftImg8bit" / "train").rglob("*_leftImg8bit.png"))
    assert disk == imgs
    assert all((root / gt_path_for_cityscapes_train(p)).is_file() for p in imgs)


@pytest.mark.parametrize("bad", [
    "leftImg8bit/val/frankfurt/frankfurt_000000_000019_leftImg8bit.png",
    "leftImg8bit/test/berlin/berlin_000000_000019_leftImg8bit.png",
    "gtFine/train/aachen/aachen_000000_000019_gtFine_labelIds.png",
    "leftImg8bit/train/../val/aachen/x_leftImg8bit.png",
    "D:/data/leftImg8bit/train/aachen/x_leftImg8bit.png",
    "/data/leftImg8bit/train/aachen/x_leftImg8bit.png",
    "leftImg8bit/train/aachen/x.png",
])
def test_cityscapes_train_guard_blocks(bad):
    with pytest.raises(CityscapesPathError):
        check_cityscapes_train_path(bad)


def test_cityscapes_train_guard_accepts_backslash():
    assert check_cityscapes_train_path("leftImg8bit\\train\\aachen\\aachen_000000_000019_leftImg8bit.png") == \
        "leftImg8bit/train/aachen/aachen_000000_000019_leftImg8bit.png"


# (b) dataset trên dữ liệu tổng hợp, mode="eval" (không crop/flip ngẫu nhiên -> dễ kiểm tra giá trị)
def test_dataset_synthetic_eval_mode(tmp_path):
    rel = "leftImg8bit/train/aachen/aachen_000000_000001_leftImg8bit.png"
    im = np.zeros((64, 128, 3), np.uint8)
    im[..., 0] = 10   # cv2 lưu BGR: B=10
    im[..., 2] = 200  # R=200; sau đảo BGR->RGB, kênh 0 phải là R
    raw = np.full((64, 128), 7, np.uint8)  # id 7 -> trainId 0 (road)
    raw[:, :32] = 26   # id 26 -> trainId 13 (car)
    raw[0, 0] = 33     # id 33 -> trainId 18 (bicycle)
    (tmp_path / "leftImg8bit/train/aachen").mkdir(parents=True)
    (tmp_path / "gtFine/train/aachen").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / rel), im)
    cv2.imwrite(str(tmp_path / gt_path_for_cityscapes_train(rel)), raw)
    lst = tmp_path / "l.txt"
    lst.write_text(rel + "\n", encoding="utf-8")
    ds = CityscapesTrain(tmp_path, lst, CFG["data"], mode="eval")
    x, y = ds[0]
    assert x.shape == (3, 64, 128) and x.dtype == torch.float32
    assert y.shape == (64, 128) and y.dtype == torch.int64
    assert y[0, 0] == 18 and y[1, 0] == 13 and y[0, 100] == 0
    assert set(torch.unique(y).tolist()) <= set(range(19)) | {255}
    mean, std = CFG["data"]["mean"], CFG["data"]["std"]  # RGB: R=200, B=10
    assert torch.allclose(x[0, 0, 0], torch.tensor((200 / 255 - mean[0]) / std[0]), atol=1e-5)
    assert torch.allclose(x[2, 0, 0], torch.tensor((10 / 255 - mean[2]) / std[2]), atol=1e-5)


def test_dataset_train_mode_shapes(tmp_path):
    rel = "leftImg8bit/train/aachen/aachen_000000_000002_leftImg8bit.png"
    im = np.random.default_rng(0).integers(0, 256, size=(64, 128, 3), dtype=np.uint8)
    raw = np.full((64, 128), 7, np.uint8)
    (tmp_path / "leftImg8bit/train/aachen").mkdir(parents=True)
    (tmp_path / "gtFine/train/aachen").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / rel), im)
    cv2.imwrite(str(tmp_path / gt_path_for_cityscapes_train(rel)), raw)
    lst = tmp_path / "l.txt"
    lst.write_text(rel + "\n", encoding="utf-8")
    data_cfg = dict(CFG["data"])
    data_cfg["crop_size"] = [32, 32]
    ds = CityscapesTrain(tmp_path, lst, data_cfg, mode="train", seed=0)
    x, y = ds[0]
    assert x.shape == (3, 32, 32) and x.dtype == torch.float32
    assert y.shape == (32, 32) and y.dtype == torch.int64
