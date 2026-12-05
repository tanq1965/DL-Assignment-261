import numpy as np
import pytest

from src.data.p1.weather_aug import ConditionAwareWeather, FogAug, NightAug, RandomWeather

WEATHER_CFG = {
    "fog": {"enabled": True, "t_range": [0.4, 0.8], "airlight_rgb": [220, 220, 220]},
    "night": {"enabled": True, "gamma_range": [1.4, 2.4], "brightness_range": [0.35, 0.7],
              "contrast_range": [0.55, 0.9]},
}


def test_fog_moves_toward_airlight_and_preserves_label():
    im = np.full((8, 8, 3), 30, np.uint8)
    lb = np.arange(64, dtype=np.uint8).reshape(8, 8)
    rng = np.random.default_rng(0)
    aug = FogAug(t_range=(0.5, 0.5), airlight_rgb=(220, 220, 220))
    out_im, out_lb = aug(im, lb, rng)
    assert out_im.shape == im.shape and out_im.dtype == np.uint8
    assert (out_lb == lb).all()  # nhãn không đổi (appearance-only)
    assert out_im.mean() > im.mean()  # t=0.5 -> nửa đường tới airlight (220) > 30


def test_fog_identity_at_t1():
    im = np.full((4, 4, 3), 77, np.uint8)
    lb = np.zeros((4, 4), np.uint8)
    rng = np.random.default_rng(0)
    aug = FogAug(t_range=(1.0, 1.0), airlight_rgb=(220, 220, 220))
    out_im, _ = aug(im, lb, rng)
    assert (out_im == im).all()  # t=1 -> không pha airlight


def test_night_darkens_and_preserves_label():
    im = np.full((8, 8, 3), 200, np.uint8)
    lb = np.arange(64, dtype=np.uint8).reshape(8, 8)
    rng = np.random.default_rng(0)
    aug = NightAug(gamma_range=(2.0, 2.0), brightness_range=(0.5, 0.5), contrast_range=(1.0, 1.0))
    out_im, out_lb = aug(im, lb, rng)
    assert out_im.shape == im.shape and out_im.dtype == np.uint8
    assert (out_lb == lb).all()
    assert out_im.mean() < im.mean()  # gamma>1 + brightness<1 -> luôn tối hơn


def test_night_identity_at_neutral_params():
    im = np.full((4, 4, 3), 130, np.uint8)
    lb = np.zeros((4, 4), np.uint8)
    rng = np.random.default_rng(0)
    aug = NightAug(gamma_range=(1.0, 1.0), brightness_range=(1.0, 1.0), contrast_range=(1.0, 1.0))
    out_im, _ = aug(im, lb, rng)
    # dung sai 1 mức xám: gamma=1.0 đi qua LUT float32 (arange/255)**1*255, có thể lệch 1 do làm tròn
    assert np.abs(out_im.astype(np.int16) - im.astype(np.int16)).max() <= 1


def test_fog_night_deterministic_given_seeded_rng():
    im = np.random.default_rng(1).integers(0, 256, size=(6, 6, 3), dtype=np.uint8)
    lb = np.zeros((6, 6), np.uint8)
    for aug in (FogAug(), NightAug()):
        o1, _ = aug(im, lb, np.random.default_rng(42))
        o2, _ = aug(im, lb, np.random.default_rng(42))
        assert (o1 == o2).all()


def test_random_weather_requires_at_least_one_enabled():
    with pytest.raises(ValueError):
        RandomWeather({"fog": {"enabled": False}, "night": {"enabled": False}})


def test_random_weather_dispatches_to_enabled_kind_only():
    im = np.full((5, 5, 3), 150, np.uint8)
    lb = np.zeros((5, 5), np.uint8)
    cfg = {"night": {"enabled": True, "gamma_range": [2.0, 2.0], "brightness_range": [1.0, 1.0],
                     "contrast_range": [1.0, 1.0]}}
    rw = RandomWeather(cfg)
    assert rw.kinds == ["night"]
    out_im, out_lb = rw(im, lb, np.random.default_rng(0))
    expected, _ = NightAug([2.0, 2.0], [1.0, 1.0], [1.0, 1.0])(im, lb, np.random.default_rng(0))
    # cả hai tiêu thụ đúng một lần rng.integers (chọn loại, chỉ có 1 loại) rồi 3 lần rng.uniform (NightAug)
    assert (out_im == expected).all()
    assert (out_lb == lb).all()


def test_random_weather_deterministic_given_seeded_rng():
    im = np.random.default_rng(2).integers(0, 256, size=(6, 6, 3), dtype=np.uint8)
    lb = np.zeros((6, 6), np.uint8)
    cfg = {"fog": {"enabled": True, "t_range": [0.4, 0.8], "airlight_rgb": [220, 220, 220]},
           "night": {"enabled": True, "gamma_range": [1.4, 2.4], "brightness_range": [0.35, 0.7],
                     "contrast_range": [0.55, 0.9]}}
    rw = RandomWeather(cfg)
    o1, _ = rw(im, lb, np.random.default_rng(7))
    o2, _ = rw(im, lb, np.random.default_rng(7))
    assert (o1 == o2).all()


# --- ConditionAwareWeather ---------------------------------------------------------------------

def test_condition_aware_rejects_empty_allowed():
    with pytest.raises(ValueError):
        ConditionAwareWeather(WEATHER_CFG, {"fog": {"allowed": []}})


def test_condition_aware_rejects_disallowed_kind():
    with pytest.raises(ValueError):
        ConditionAwareWeather(WEATHER_CFG, {"fog": {"allowed": ["rain"]}})


def test_condition_aware_rejects_kind_not_enabled_in_weather_cfg():
    cfg = {"fog": {"enabled": False, "t_range": [0.4, 0.8], "airlight_rgb": [220, 220, 220]},
           "night": WEATHER_CFG["night"]}
    with pytest.raises(ValueError):
        ConditionAwareWeather(cfg, {"night": {"allowed": ["fog"]}})


def test_condition_aware_unknown_real_condition_raises():
    caw = ConditionAwareWeather(WEATHER_CFG, {"fog": {"allowed": ["night"], "night_scale": 1.0}})
    with pytest.raises(ValueError):
        caw(np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4), np.uint8), np.random.default_rng(0), "night")


def test_condition_aware_never_applies_same_kind_as_real_condition():
    # policy chỉ liệt kê loại KHÁC real_condition -> dù rng chọn index nào, kind != real_condition
    policy = {"fog": {"allowed": ["night"], "night_scale": 1.0},
              "night": {"allowed": ["fog"], "fog_scale": 1.0}}
    caw = ConditionAwareWeather(WEATHER_CFG, policy)
    im = np.full((8, 8, 3), 130, np.uint8)
    lb = np.zeros((8, 8), np.uint8)
    for seed in range(5):
        out_fog_real, _ = caw(im.copy(), lb, np.random.default_rng(seed), "fog")
        out_night_real, _ = caw(im.copy(), lb, np.random.default_rng(seed), "night")
        # fog thật -> chỉ NightAug (tối hơn, không pha xám sáng airlight); night thật -> chỉ FogAug
        assert out_fog_real.mean() < im.mean()      # NightAug luôn làm tối (gamma>1, brightness<1)
        assert out_night_real.mean() > im.mean()    # FogAug với t<1 pha về airlight sáng (220) > 130


def test_condition_aware_identity_at_scale_zero():
    policy = {"fog": {"allowed": ["night"], "night_scale": 0.0}}
    caw = ConditionAwareWeather(WEATHER_CFG, policy)
    im = np.random.default_rng(3).integers(0, 256, size=(6, 6, 3), dtype=np.uint8)
    lb = np.zeros((6, 6), np.uint8)
    out_im, out_lb = caw(im.copy(), lb, np.random.default_rng(0), "fog")
    assert np.abs(out_im.astype(np.int16) - im.astype(np.int16)).max() <= 1  # scale=0 -> ~giữ nguyên
    assert (out_lb == lb).all()


def test_condition_aware_scale_one_matches_full_intensity_aug():
    policy = {"night": {"allowed": ["fog"], "fog_scale": 1.0}}
    caw = ConditionAwareWeather(WEATHER_CFG, policy)
    im = np.random.default_rng(4).integers(0, 256, size=(6, 6, 3), dtype=np.uint8)
    lb = np.zeros((6, 6), np.uint8)
    out_im, _ = caw(im.copy(), lb, np.random.default_rng(9), "night")
    expected, _ = FogAug(WEATHER_CFG["fog"]["t_range"], WEATHER_CFG["fog"]["airlight_rgb"])(
        im.copy(), lb, np.random.default_rng(9))
    assert (out_im == expected).all()


def test_condition_aware_deterministic_given_seeded_rng():
    policy = {"rain": {"allowed": ["fog", "night"], "fog_scale": 0.8, "night_scale": 0.8}}
    caw = ConditionAwareWeather(WEATHER_CFG, policy)
    im = np.random.default_rng(5).integers(0, 256, size=(6, 6, 3), dtype=np.uint8)
    lb = np.zeros((6, 6), np.uint8)
    o1, _ = caw(im.copy(), lb, np.random.default_rng(11), "rain")
    o2, _ = caw(im.copy(), lb, np.random.default_rng(11), "rain")
    assert (o1 == o2).all()
