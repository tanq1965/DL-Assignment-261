import logging
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data import acdc_dataset as ad
from src.data.acdc_dataset import ACDCDataset, TestSetAccessError, check_test_guard, make_loader
from src.data.transforms import (RandomHorizontalFlip, RandomResizedCrop, resize_for_model,
                                 round_up_size, upsample_logits)
from src.engine.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "base.yaml")
DATA = CFG["data"]
SAMPLE = ROOT / "data_sample"
needs_sample = pytest.mark.skipif(not SAMPLE.exists(), reason="chưa có data_sample/")


def sample_list(tmp_path):
    rel = sorted(p.relative_to(SAMPLE).as_posix() for p in (SAMPLE / "rgb_anon").rglob("*.png"))
    lst = tmp_path / "sample_list.txt"
    lst.write_text("\n".join(rel) + "\n", encoding="utf-8")
    return lst, rel


# ---------------- guard (đối tượng: từng đường dẫn tương đối so với root) ----------------
def test_guard_i_group_valid_and_sample_not_blocked():
    rel = [l for l in (ROOT / "splits" / ad.GROUP_VALID_LIST).read_text(encoding="utf-8").split() if l]
    assert check_test_guard(ROOT / "data", ad.GROUP_VALID_LIST, rel) is False
    assert check_test_guard(SAMPLE, "x.txt", ["rgb_anon/fog/train/GOPR0475/a_rgb_anon.png"]) is False


def test_guard_ii_test_list_name_blocked():
    with pytest.raises(TestSetAccessError):
        check_test_guard("r", "acdc_test_clean.txt", ["rgb_anon/fog/train/S/a_rgb_anon.png"])


def test_guard_iii_windows_backslash_val_blocked():
    with pytest.raises(TestSetAccessError):
        check_test_guard("r", "x.txt", ["rgb_anon\\fog\\val\\GOPR0475\\a_rgb_anon.png"])


def test_guard_iv_trainval_not_blocked():
    assert not check_test_guard("r", "x.txt", ["rgb_anon/trainval/fog/train/S/a_rgb_anon.png",
                                                "rgb_anon/fog/train/acdc_val_TEST/a.png"])


def test_guard_v_parent_dir_named_test_not_blocked(tmp_path):
    root = tmp_path / "test" / "acdc"
    assert check_test_guard(root, "x.txt", ["rgb_anon/fog/train/S/a_rgb_anon.png"]) is False
    absolute = str(root / "rgb_anon" / "fog" / "train" / "S" / "a_rgb_anon.png")
    assert check_test_guard(root, "x.txt", [absolute]) is False


def test_guard_vi_val_under_root_blocked(tmp_path):
    root = tmp_path / "test" / "acdc"
    with pytest.raises(TestSetAccessError):
        check_test_guard(root, "x.txt", ["rgb_anon/fog/val/S/a_rgb_anon.png"])
    with pytest.raises(TestSetAccessError):
        check_test_guard(root, "x.txt", [str(root / "rgb_anon" / "fog" / "val" / "S" / "a.png")])


def test_guard_allow_test_logs_once(caplog):
    with caplog.at_level(logging.WARNING, logger="acdc_dataset"):
        assert check_test_guard("r", "x.txt", ["rgb_anon/fog/val/S/a.png"], allow_test=True) is True
    assert len([r for r in caplog.records if "allow_test=True" in r.getMessage()]) == 1


def test_guard_outside_root_error(tmp_path):
    with pytest.raises(ValueError):
        check_test_guard(tmp_path / "a", "x.txt", [str(tmp_path / "b" / "f.png")])


def test_dataset_refuses_val_list(tmp_path):
    lst = tmp_path / "l.txt"
    lst.write_text("rgb_anon/fog/val/S/a_rgb_anon.png\n", encoding="utf-8")
    with pytest.raises(TestSetAccessError):
        ACDCDataset(tmp_path, lst, DATA, "eval")


# ---------------- transforms (dữ liệu giả) ----------------
def test_crop_pad_and_shapes():
    rng = np.random.default_rng(0)
    im = np.full((100, 200, 3), 7, np.uint8)
    lb = np.zeros((100, 200), np.uint8)
    t = RandomResizedCrop([0.25, 0.25], [64, 128])  # ảnh co còn 25x50 -> phải pad
    o_im, o_lb = t(im, lb, rng)
    assert o_im.shape == (64, 128, 3) and o_lb.shape == (64, 128)
    assert set(np.unique(o_lb)) <= {0, 255} and 255 in np.unique(o_lb)  # nhãn pad = 255
    assert o_im.min() == 0  # ảnh pad 0


def test_flip_straight_logic():
    im = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    lb = np.array([[1, 2], [3, 4]], np.uint8)
    rng = np.random.default_rng(1)
    o_im, o_lb = RandomHorizontalFlip(p=1.0)(im, lb, rng)
    assert (o_lb == lb[:, ::-1]).all()
    o_im, o_lb = RandomHorizontalFlip(p=0.0)(im, lb, rng)
    assert (o_lb == lb).all()


def test_round_up_and_resize():
    assert round_up_size((1080, 1920), 32) == [1088, 1920]
    x = torch.zeros(1, 3, 1080, 1920)
    assert resize_for_model(x, None, 32, True).shape[2:] == (1088, 1920)
    assert upsample_logits(torch.zeros(1, 19, 136, 240), (1080, 1920)).shape[2:] == (1080, 1920)


# ---------------- data_sample THẬT ----------------
@needs_sample
def test_sample_eval_shapes_values(tmp_path):
    lst, rel = sample_list(tmp_path)
    ds = ACDCDataset(SAMPLE, lst, DATA, "eval")
    assert len(ds) == len(rel) == 12
    for i in range(len(ds)):
        im, lb = ds[i]
        assert im.dtype == torch.float32 and im.shape == (3, 1080, 1920)
        assert lb.dtype == torch.int64 and lb.shape == (1080, 1920)
        vals = set(torch.unique(lb).tolist())
        assert vals <= (set(range(19)) | {255}), vals
        assert -2.0 < im.min() and im.max() < 3.3  # (0-mean)/std ... (1-mean)/std
        assert torch.isfinite(im).all()


@needs_sample
def test_sample_train_shapes(tmp_path):
    lst, _ = sample_list(tmp_path)
    ds = ACDCDataset(SAMPLE, lst, DATA, "train", seed=3)
    im, lb = ds[0]
    assert im.shape == (3, *DATA["crop_size"]) and lb.shape == tuple(DATA["crop_size"])
    assert im.dtype == torch.float32 and lb.dtype == torch.int64
    assert set(torch.unique(lb).tolist()) <= (set(range(19)) | {255})


# ---------------- seed / tái lập ----------------
def _epoch(ds, seed, workers=0):
    dl = make_loader(ds, batch_size=2, shuffle=True, seed=seed, num_workers=workers)
    return [(x.clone(), y.clone()) for x, y in dl]


@needs_sample
def test_reproducible_same_seed_and_differs(tmp_path):
    lst, _ = sample_list(tmp_path)
    ds = ACDCDataset(SAMPLE, lst, DATA, "train")
    a, b, c = _epoch(ds, 11), _epoch(ds, 11), _epoch(ds, 12)
    assert all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(a, b))
    assert any(not torch.equal(x[0], y[0]) for x, y in zip(a, c))


@needs_sample
def test_reproducible_with_workers(tmp_path):
    lst, _ = sample_list(tmp_path)
    ds = ACDCDataset(SAMPLE, lst, DATA, "train")
    a, b = _epoch(ds, 5, workers=2), _epoch(ds, 5, workers=2)
    assert all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(a, b))


# ---------------- train/valid không trùng ----------------
def test_train_valid_no_overlap():
    tr = set((ROOT / "splits" / ad.TRAIN_LIST).read_text(encoding="utf-8").split())
    va = set((ROOT / "splits" / ad.GROUP_VALID_LIST).read_text(encoding="utf-8").split())
    assert tr and va and not (tr & va)
