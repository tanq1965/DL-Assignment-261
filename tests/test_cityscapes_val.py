import ast
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.data.acdc_dataset import ACDCDataset, TestSetAccessError, check_test_guard
from src.data.cityscapes_labels import build_lut, labels_info
from src.data.cityscapes_val import (CityscapesPathError, CityscapesVal, check_cityscapes_val_path,
                                     gt_path_for_cityscapes)
from src.data.transforms import resize_for_model
from src.engine.config import load_config, load_paths
from src.engine.measure import net_input_size

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "base.yaml")
SPLIT = ROOT / "splits" / "cityscapes_val.txt"
sys.path.insert(0, str(ROOT / "scripts"))


# (a) 500 ảnh, 500 nhãn, mỗi ảnh một nhãn
def test_split_500_images_one_label_each():
    imgs = [l for l in SPLIT.read_text(encoding="utf-8").splitlines() if l]
    assert len(imgs) == 500 and len(set(imgs)) == 500 and imgs == sorted(imgs)
    gts = [l.strip() for l in (ROOT / "data_lists" / "gtFine_trainvaltest.txt").read_text(encoding="utf-8").splitlines()]
    val_gts = [g for g in gts if g.startswith("gtFine/val/") and g.endswith("_gtFine_labelIds.png")]
    assert len(val_gts) == 500
    mapped = [gt_path_for_cityscapes(p) for p in imgs]
    assert sorted(mapped) == sorted(val_gts) and len(set(mapped)) == 500
    for p in imgs:
        check_cityscapes_val_path(p)


def test_split_regenerates_identically(tmp_path):
    import make_cityscapes_val_list as m
    imgs = m.from_listing(ROOT / "data_lists" / "leftImg8bit_trainvaltest.txt", ROOT / "data_lists" / "gtFine_trainvaltest.txt")
    assert "\n".join(imgs) + "\n" == SPLIT.read_text(encoding="utf-8")


def test_split_on_disk_if_available():
    try:
        root = Path(load_paths("local")["cityscapes_root"])
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"không đọc được cityscapes_root: {e}")
    if not (root / "leftImg8bit" / "val").is_dir():
        pytest.skip(f"không có dữ liệu Cityscapes val ở {root} (chỉ có trên máy đã giải nén)")
    imgs = [l for l in SPLIT.read_text(encoding="utf-8").splitlines() if l]
    disk = sorted(p.relative_to(root).as_posix() for p in (root / "leftImg8bit" / "val").rglob("*_leftImg8bit.png"))
    assert disk == imgs
    assert all((root / gt_path_for_cityscapes(p)).is_file() for p in imgs)


# (b) ánh xạ nhãn
def test_lut_known_values():
    lut = build_lut(255)
    assert lut[7] == 0 and lut[26] == 13 and lut[33] == 18
    for v in (0, 1, 2, 3, 4, 5, 6, 9, 10, 14, 15, 16, 18, 29, 30, 34, 100, 254, 255):
        assert lut[v] == 255, v
    raw = np.arange(256, dtype=np.uint8).reshape(16, 16)
    out = lut[raw]
    assert set(np.unique(out).tolist()) == set(range(19)) | {255}


def test_lut_matches_original_lb_map_on_0_33():
    # dựng lại lb_map đúng kiểu gốc (cityscapes_cv2.py:63-70) từ bảng đã chép
    lb_map = np.arange(256).astype(np.uint8)
    for el in labels_info:
        if el["trainId"] < 0:
            lb_map[el["id"]] = 255
            continue
        lb_map[el["id"]] = el["trainId"]
    lut = build_lut(255)
    assert (lut[:34] == lb_map[:34]).all()
    assert (lb_map[34:255] == np.arange(34, 255)).all() and (lut[34:] == 255).all()  # chỗ khác có chủ đích


def test_labels_table_equals_third_party_ref():
    ref = ROOT / "third_party_ref" / "cityscapes_cv2.py"
    if not ref.exists():
        pytest.skip("không có third_party_ref/cityscapes_cv2.py (bị ignore, chỉ có trên máy A)")
    tree = ast.parse(ref.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "labels_info")
    orig = ast.literal_eval(node.value)
    assert len(orig) == len(labels_info) == 35
    for a, b in zip(orig, labels_info):
        assert a == b


# (c) 1024x2048 vào mạng không bị đổi
def test_1024x2048_unchanged():
    x = torch.randn(1, 3, 1024, 2048)
    y = resize_for_model(x, None, CFG["data"]["eval_round_divisor"], CFG["data"]["align_corners"])
    assert y.shape == x.shape and torch.equal(y, x)
    assert net_input_size(None, [1024, 2048]) == [1024, 2048]


# (d) guard ACDC không bị ảnh hưởng; guard Cityscapes
def test_acdc_guard_still_blocks(tmp_path):
    with pytest.raises(TestSetAccessError):
        check_test_guard("r", "acdc_test_clean.txt", ["rgb_anon/fog/train/S/a_rgb_anon.png"])
    with pytest.raises(TestSetAccessError):
        check_test_guard("r", "x.txt", ["rgb_anon/fog/val/S/a_rgb_anon.png"])
    lst = tmp_path / "l.txt"
    lst.write_text("rgb_anon/night/val/GOPR0351/a_rgb_anon.png\n", encoding="utf-8")
    with pytest.raises(TestSetAccessError):
        ACDCDataset(tmp_path, lst, CFG["data"], "eval")


@pytest.mark.parametrize("bad", [
    "leftImg8bit/train/aachen/aachen_000000_000019_leftImg8bit.png",
    "leftImg8bit/test/berlin/berlin_000000_000019_leftImg8bit.png",
    "gtFine/val/frankfurt/frankfurt_000000_000294_gtFine_labelIds.png",
    "leftImg8bit/val/../train/aachen/x_leftImg8bit.png",
    "D:/data/leftImg8bit/val/frankfurt/x_leftImg8bit.png",
    "/data/leftImg8bit/val/frankfurt/x_leftImg8bit.png",
    "leftImg8bit/val/frankfurt/x.png",
])
def test_cityscapes_guard_blocks(bad):
    with pytest.raises(CityscapesPathError):
        check_cityscapes_val_path(bad)


def test_cityscapes_guard_accepts_backslash():
    assert check_cityscapes_val_path("leftImg8bit\\val\\lindau\\lindau_000000_000019_leftImg8bit.png") == \
        "leftImg8bit/val/lindau/lindau_000000_000019_leftImg8bit.png"


# (e) dataset trên dữ liệu tổng hợp
def test_dataset_synthetic(tmp_path):
    rel = "leftImg8bit/val/frankfurt/frankfurt_000000_000001_leftImg8bit.png"
    im = np.zeros((64, 128, 3), np.uint8)
    im[..., 0] = 10   # cv2 lưu BGR: B=10
    im[..., 2] = 200  # R=200; sau đảo BGR->RGB, kênh 0 phải là R
    raw = np.full((64, 128), 7, np.uint8)
    raw[:, :32] = 26
    raw[:, 32:64] = 0
    raw[0, 0] = 33
    (tmp_path / "leftImg8bit/val/frankfurt").mkdir(parents=True)
    (tmp_path / "gtFine/val/frankfurt").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / rel), im)
    cv2.imwrite(str(tmp_path / gt_path_for_cityscapes(rel)), raw)
    lst = tmp_path / "l.txt"
    lst.write_text(rel + "\n", encoding="utf-8")
    ds = CityscapesVal(tmp_path, lst, CFG["data"])
    x, y, h = ds[0]
    assert x.shape == (3, 64, 128) and x.dtype == torch.float32
    assert y.shape == (64, 128) and y.dtype == torch.int64
    assert y[0, 0] == 18 and y[1, 0] == 13 and y[0, 40] == 255 and y[0, 100] == 0
    assert set(torch.unique(y).tolist()) <= set(range(19)) | {255}
    assert h.dtype == torch.int64 and h.shape == (256,) and int(h.sum()) == 64 * 128
    assert [v for v in range(256) if h[v] > 0] == [0, 7, 26, 33]
    mean, std = CFG["data"]["mean"], CFG["data"]["std"]  # RGB: R=200, B=10
    assert torch.allclose(x[0, 0, 0], torch.tensor((200 / 255 - mean[0]) / std[0]), atol=1e-5)
    assert torch.allclose(x[2, 0, 0], torch.tensor((10 / 255 - mean[2]) / std[2]), atol=1e-5)


# (f) IoU "+1" và phán quyết
def test_iou_plus1_and_judge():
    import eval_model as em
    mat = torch.tensor([[8, 2, 0], [1, 4, 0], [0, 0, 0]], dtype=torch.int64)  # lớp 2 vắng mặt
    m, ious = em.iou_plus1(mat)
    assert ious[0] == pytest.approx(8 / (8 + 1 + 2 + 1)) and ious[1] == pytest.approx(4 / (4 + 2 + 1 + 1))
    assert ious[2] == 0.0 and m == pytest.approx((ious[0] + ious[1] + 0.0) / 3)  # lớp vắng vẫn vào mean
    crit = load_config(ROOT / "configs" / "eval_b0_cityscapes.yaml")["criterion"]
    assert crit["pass"] == [73.1, 75.1] and crit["review"] == [71.1, 77.1]
    assert em.judge(74.52, crit) == "ĐẠT" and em.judge(73.1, crit) == "ĐẠT" and em.judge(75.1, crit) == "ĐẠT"
    assert em.judge(73.0, crit) == "CẦN XEM LẠI" and em.judge(77.1, crit) == "CẦN XEM LẠI"
    assert em.judge(71.0, crit) == "KHÔNG ĐẠT" and em.judge(77.2, crit) == "KHÔNG ĐẠT"


def test_eval_config_reference():
    ec = load_config(ROOT / "configs" / "eval_b0_cityscapes.yaml")
    assert ec["reference"]["miou_plus1"] == 74.52 and ec["batch_size"] == 1 and ec["dataset"] == "cityscapes_val"


def test_sha256_file(tmp_path):
    import hashlib
    from src.engine.runtime import sha256_file
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc" * 1000)
    assert sha256_file(p, chunk=7) == hashlib.sha256(b"abc" * 1000).hexdigest()
