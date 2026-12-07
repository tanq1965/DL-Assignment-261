import cv2
import numpy as np
import pytest
import torch

from src.data.cityscapes_train import CityscapesPathError
from src.data.p3.cityscapes_weather_consistency_dataset import CityscapesWeatherConsistencyDataset

SMALL_DATA_CFG = {
    "scale_range": [1.0, 1.0],
    "crop_size": [32, 32],
    "hflip_p": 0.0,
    "color_jitter": {"enabled": False},
    "mean": [0.0, 0.0, 0.0],
    "std": [1.0, 1.0, 1.0],
    "pixel_scale": 255.0,
}
SMALL_WEATHER_CFG = {
    "night": {"enabled": True, "gamma_range": [2.0, 2.0], "brightness_range": [1.0, 1.0],
              "contrast_range": [1.0, 1.0]},
}


def _write_fake_sample(tmp_path, city="aachen", stem="aachen_000000_000001"):
    rgb_dir = tmp_path / "leftImg8bit" / "train" / city
    gt_dir = tmp_path / "gtFine" / "train" / city
    rgb_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)
    im = np.random.default_rng(0).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    raw = np.full((64, 64), 7, np.uint8)  # id 7 -> trainId 0 (road), hợp lệ cho mọi pixel
    cv2.imwrite(str(rgb_dir / f"{stem}_leftImg8bit.png"), im)
    cv2.imwrite(str(gt_dir / f"{stem}_gtFine_labelIds.png"), raw)
    rel = f"leftImg8bit/train/{city}/{stem}_leftImg8bit.png"
    lst = tmp_path / "list.txt"
    lst.write_text(rel + "\n", encoding="utf-8")
    return lst


def test_refuses_val_path(tmp_path):
    lst = _write_fake_sample(tmp_path)
    bad = tmp_path / "list_val.txt"
    bad.write_text(lst.read_text(encoding="utf-8").replace("/train/", "/val/"), encoding="utf-8")
    with pytest.raises(CityscapesPathError):
        CityscapesWeatherConsistencyDataset(tmp_path, bad, SMALL_DATA_CFG, SMALL_WEATHER_CFG)


def test_paired_views_shapes_and_dtypes(tmp_path):
    lst = _write_fake_sample(tmp_path)
    ds = CityscapesWeatherConsistencyDataset(tmp_path, lst, SMALL_DATA_CFG, SMALL_WEATHER_CFG, seed=0, ignore_label=255)
    x_clean, x_weather, y = ds[0]
    assert x_clean.shape == (3, 32, 32) and x_weather.shape == (3, 32, 32)
    assert y.shape == (32, 32)
    assert x_clean.dtype == torch.float32 and x_weather.dtype == torch.float32 and y.dtype == torch.int64
    assert set(torch.unique(y).tolist()) <= set(range(19)) | {255}
    # mọi pixel nhãn thô = 7 -> trainId 0 (road)
    assert set(torch.unique(y).tolist()) == {0}
    # night (gamma=2) luôn làm tối -> hai view khác nhau trên ảnh ngẫu nhiên
    assert not torch.equal(x_clean, x_weather)


def test_deterministic_same_seed(tmp_path):
    lst = _write_fake_sample(tmp_path)
    ds1 = CityscapesWeatherConsistencyDataset(tmp_path, lst, SMALL_DATA_CFG, SMALL_WEATHER_CFG, seed=5, ignore_label=255)
    ds2 = CityscapesWeatherConsistencyDataset(tmp_path, lst, SMALL_DATA_CFG, SMALL_WEATHER_CFG, seed=5, ignore_label=255)
    a, b = ds1[0], ds2[0]
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_differs_across_seeds(tmp_path):
    lst = _write_fake_sample(tmp_path)
    ds1 = CityscapesWeatherConsistencyDataset(tmp_path, lst, SMALL_DATA_CFG, SMALL_WEATHER_CFG, seed=5, ignore_label=255)
    ds2 = CityscapesWeatherConsistencyDataset(tmp_path, lst, SMALL_DATA_CFG, SMALL_WEATHER_CFG, seed=6, ignore_label=255)
    a, b = ds1[0], ds2[0]
    assert not torch.equal(a[0], b[0]) or not torch.equal(a[2], b[2])
