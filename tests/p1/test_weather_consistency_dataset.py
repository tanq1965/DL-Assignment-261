import cv2
import numpy as np
import torch

import pytest

from src.data.acdc_dataset import TestSetAccessError
from src.data.p1.weather_consistency_dataset import ACDCConditionAwareWeatherDataset, ACDCWeatherConsistencyDataset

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


def _write_fake_sample(tmp_path, cond="fog", split="train", seq="GOPR0001", stem="frame1"):
    rgb_dir = tmp_path / "rgb_anon" / cond / split / seq
    gt_dir = tmp_path / "gt" / cond / split / seq
    rgb_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)
    im = np.random.default_rng(0).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    lb = np.random.default_rng(1).integers(0, 19, size=(64, 64)).astype(np.uint8)
    cv2.imwrite(str(rgb_dir / f"{stem}_rgb_anon.png"), im)
    cv2.imwrite(str(gt_dir / f"{stem}_gt_labelTrainIds.png"), lb)
    rel = f"rgb_anon/{cond}/{split}/{seq}/{stem}_rgb_anon.png"
    lst = tmp_path / "list.txt"
    lst.write_text(rel + "\n", encoding="utf-8")
    return lst


def test_refuses_test_list(tmp_path):
    lst = _write_fake_sample(tmp_path, split="train")
    # chỉnh tên list để guard coi là test set, như test_acdc_dataset.test_dataset_refuses_val_list
    val_lst = tmp_path / "acdc_test_clean.txt"
    val_lst.write_text(lst.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(TestSetAccessError):
        ACDCWeatherConsistencyDataset(tmp_path, val_lst, SMALL_DATA_CFG, SMALL_WEATHER_CFG)


def test_refuses_val_path(tmp_path):
    lst = _write_fake_sample(tmp_path, split="train")
    bad = tmp_path / "list_val.txt"
    bad.write_text(lst.read_text(encoding="utf-8").replace("/train/", "/val/"), encoding="utf-8")
    with pytest.raises(TestSetAccessError):
        ACDCWeatherConsistencyDataset(tmp_path, bad, SMALL_DATA_CFG, SMALL_WEATHER_CFG)


def test_paired_views_shapes_and_dtypes(tmp_path):
    lst = _write_fake_sample(tmp_path)
    ds = ACDCWeatherConsistencyDataset(tmp_path, lst, SMALL_DATA_CFG, SMALL_WEATHER_CFG, seed=0, ignore_label=255)
    x_clean, x_weather, y = ds[0]
    assert x_clean.shape == (3, 32, 32) and x_weather.shape == (3, 32, 32)
    assert y.shape == (32, 32)
    assert x_clean.dtype == torch.float32 and x_weather.dtype == torch.float32 and y.dtype == torch.int64
    # night (gamma=2) luôn làm tối -> hai view khác nhau trên ảnh ngẫu nhiên
    assert not torch.equal(x_clean, x_weather)


def test_deterministic_same_seed(tmp_path):
    lst = _write_fake_sample(tmp_path)
    ds1 = ACDCWeatherConsistencyDataset(tmp_path, lst, SMALL_DATA_CFG, SMALL_WEATHER_CFG, seed=5, ignore_label=255)
    ds2 = ACDCWeatherConsistencyDataset(tmp_path, lst, SMALL_DATA_CFG, SMALL_WEATHER_CFG, seed=5, ignore_label=255)
    a = ds1[0]
    b = ds2[0]
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_differs_across_seeds(tmp_path):
    lst = _write_fake_sample(tmp_path)
    ds1 = ACDCWeatherConsistencyDataset(tmp_path, lst, SMALL_DATA_CFG, SMALL_WEATHER_CFG, seed=5, ignore_label=255)
    ds2 = ACDCWeatherConsistencyDataset(tmp_path, lst, SMALL_DATA_CFG, SMALL_WEATHER_CFG, seed=6, ignore_label=255)
    a = ds1[0]
    b = ds2[0]
    assert not torch.equal(a[0], b[0]) or not torch.equal(a[2], b[2])


# --- ACDCConditionAwareWeatherDataset ------------------------------------------------------------

FULL_WEATHER_CFG = {
    "fog": {"enabled": True, "t_range": [0.4, 0.8], "airlight_rgb": [220, 220, 220]},
    "night": {"enabled": True, "gamma_range": [1.4, 2.4], "brightness_range": [0.35, 0.7],
              "contrast_range": [0.55, 0.9]},
}
# ảnh fake dựng bởi _write_fake_sample dùng cond="fog" mặc định -> policy chỉ cần khai cho "fog"
FOG_ONLY_POLICY = {"fog": {"allowed": ["night"], "night_scale": 1.0}}


def test_condition_aware_dataset_shapes_and_dtypes(tmp_path):
    lst = _write_fake_sample(tmp_path, cond="fog")
    ds = ACDCConditionAwareWeatherDataset(tmp_path, lst, SMALL_DATA_CFG, FULL_WEATHER_CFG, FOG_ONLY_POLICY,
                                           seed=0, ignore_label=255)
    x_clean, x_weather, y = ds[0]
    assert x_clean.shape == (3, 32, 32) and x_weather.shape == (3, 32, 32)
    assert y.shape == (32, 32)
    assert not torch.equal(x_clean, x_weather)  # NightAug luôn làm tối -> khác view clean


def test_condition_aware_dataset_uses_real_condition_from_path(tmp_path):
    # ảnh THẬT thuộc "fog" -> policy chỉ cho phép "night" (không bao giờ FogAug-lên-fog); kiểm bằng cách
    # policy cho "night" (không dùng tới, vì ảnh là fog) cố ý để trống/raise nếu bị gọi nhầm real_condition.
    lst = _write_fake_sample(tmp_path, cond="fog")
    policy = {"fog": {"allowed": ["night"], "night_scale": 1.0}}  # không có "night" key -> raise nếu cond sai
    ds = ACDCConditionAwareWeatherDataset(tmp_path, lst, SMALL_DATA_CFG, FULL_WEATHER_CFG, policy,
                                           seed=0, ignore_label=255)
    ds[0]  # không raise -> xác nhận dataset đã đọc đúng real_condition="fog" từ path (không phải "night")


def test_condition_aware_dataset_deterministic_same_seed(tmp_path):
    lst = _write_fake_sample(tmp_path, cond="fog")
    ds1 = ACDCConditionAwareWeatherDataset(tmp_path, lst, SMALL_DATA_CFG, FULL_WEATHER_CFG, FOG_ONLY_POLICY,
                                            seed=5, ignore_label=255)
    ds2 = ACDCConditionAwareWeatherDataset(tmp_path, lst, SMALL_DATA_CFG, FULL_WEATHER_CFG, FOG_ONLY_POLICY,
                                            seed=5, ignore_label=255)
    a, b = ds1[0], ds2[0]
    assert all(torch.equal(x, y) for x, y in zip(a, b))
