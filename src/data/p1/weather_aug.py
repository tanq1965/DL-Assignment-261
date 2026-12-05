"""Augmentation mô phỏng thời tiết/ánh sáng cho method P (Person B): weather-aug + consistency loss.

Chỉ sửa MÀU/ĐỘ SÁNG, không sửa hình học -> nhãn không đổi. Ảnh vào/ra numpy uint8 [H, W, 3] RGB, cùng
quy ước với src/data/transforms.py (gọi là step riêng, SAU crop/flip, TRƯỚC ToTensor). Mọi ngẫu nhiên lấy
từ `rng` (numpy Generator) do caller cung cấp, không dùng RNG toàn cục -> __call__(im, lb, rng) -> (im, lb).

Mã riêng của B (không sửa src/data/transforms.py của A); phong cách lớp bám theo ColorJitter ở đó
(LUT 256 giá trị, rồi index bằng ảnh) để dễ so sánh/đối chiếu trong báo cáo.
"""
import numpy as np


class FogAug:
    """Sương mù ĐỒNG NHẤT (không có depth map): I' = I*t + A*(1-t), t (transmission) lấy đều trong
    t_range, A (airlight) là màu xám sáng cố định. ĐƠN GIẢN HOÁ đã biết: không có biến thiên theo độ
    sâu cảnh (ảnh ACDC/Cityscapes không có depth map đi kèm trong repo) -> sương mù không đậm dần theo
    khoảng cách như sương thật; ghi lại trong báo cáo/docs như một hạn chế, không che giấu.
    """

    def __init__(self, t_range=(0.35, 0.8), airlight_rgb=(220, 220, 220)):
        self.t_range = tuple(t_range)
        self.airlight = np.asarray(airlight_rgb, dtype=np.float32)

    def __call__(self, im, lb, rng):
        t = float(rng.uniform(*self.t_range))
        out = im.astype(np.float32) * t + self.airlight * (1.0 - t)
        return np.clip(out, 0, 255).astype(np.uint8), lb


class NightAug:
    """Ban đêm: gamma > 1 (tối midtones) rồi giảm brightness/contrast. Công thức brightness/contrast
    là LUT giống ColorJitter._brightness/_contrast (transforms.py:80-88) nhưng CHỈ LÀM TỐI (rate < 1,
    không jitter hai chiều quanh 1 như ColorJitter), vì mục tiêu là mô phỏng ánh sáng yếu, không phải
    jitter trung tính.
    """

    def __init__(self, gamma_range=(1.4, 2.4), brightness_range=(0.35, 0.7), contrast_range=(0.55, 0.9)):
        self.gamma_range = tuple(gamma_range)
        self.brightness_range = tuple(brightness_range)
        self.contrast_range = tuple(contrast_range)

    def __call__(self, im, lb, rng):
        gamma = float(rng.uniform(*self.gamma_range))
        gamma_table = ((np.arange(256, dtype=np.float32) / 255.0) ** gamma * 255.0).clip(0, 255).astype(np.uint8)
        out = gamma_table[im]
        b_rate = float(rng.uniform(*self.brightness_range))
        b_table = np.array([i * b_rate for i in range(256)]).clip(0, 255).astype(np.uint8)
        out = b_table[out]
        c_rate = float(rng.uniform(*self.contrast_range))
        c_table = np.array([74 + (i - 74) * c_rate for i in range(256)]).clip(0, 255).astype(np.uint8)
        out = c_table[out]
        return out, lb


def _build_aug(kind, kind_cfg):
    if kind == "fog":
        return FogAug(kind_cfg["t_range"], kind_cfg["airlight_rgb"])
    if kind == "night":
        return NightAug(kind_cfg["gamma_range"], kind_cfg["brightness_range"], kind_cfg["contrast_range"])
    raise ValueError(f"loại weather aug không hỗ trợ: {kind}")


class ConditionAwareWeather:
    """Giống RandomWeather, nhưng biết `real_condition` (fog/night/rain/snow — điều kiện THẬT của ảnh
    ACDC gốc, lấy qua src/data/acdc_listing.parse_rgb) để tránh 2 vấn đề khi train trên ACDC (ảnh ACDC
    vốn đã có domain shift thật, không phải ảnh sạch như Cityscapes):

    1. Không bao giờ chồng synthetic CÙNG LOẠI lên ảnh đã THẬT thuộc loại đó (vd không FogAug lên ảnh
       fog thật, không NightAug lên ảnh night thật) -> tránh lặp/khuếch đại nhiễu cùng kiểu một cách vô
       nghĩa (sương lên sương, tối lên tối).
    2. Co hẹp cường độ augmentation về gần ảnh gốc (identity) theo hệ số `scale` riêng từng cặp
       (real_condition, synthetic_kind), đặt trong `policy`. scale=1 -> cường độ giống RandomWeather
       (dùng nguyên weather_cfg); scale=0 -> giữ ảnh y nguyên. Đặc biệt ảnh night thật: policy không
       cho phép NightAug (mục 1) và chỉ cho FogAug ở scale thấp -> không bao giờ làm tối thêm.

    policy: dict real_condition -> {"allowed": [kind, ...], "<kind>_scale": float trong [0, 1]}.
    Không sửa FogAug/NightAug/RandomWeather — ConditionAwareWeather chỉ dựng instance MỚI của
    FogAug/NightAug với range đã co hẹp mỗi lần gọi (rẻ, không giữ state), để RandomWeather giữ nguyên
    làm đối chứng (xem configs/p1/train_p1_weather_consistency.yaml).
    """

    def __init__(self, weather_cfg, policy):
        self.weather_cfg = weather_cfg
        self.policy = policy
        for cond, pol in policy.items():
            allowed = pol.get("allowed") or []
            if not allowed:
                raise ValueError(f"condition_aware_weather.{cond}.allowed trống")
            for kind in allowed:
                if kind not in ("fog", "night"):
                    raise ValueError(f"loại weather aug không hỗ trợ: {kind}")
                if not (weather_cfg.get(kind) or {}).get("enabled", False):
                    raise ValueError(
                        f"policy cho real_condition='{cond}' cho phép '{kind}' nhưng weather_cfg.{kind} "
                        "không enabled")

    @staticmethod
    def _scale_range(lo, hi, identity, scale):
        return (identity + scale * (lo - identity), identity + scale * (hi - identity))

    def _scaled_aug(self, kind, scale):
        cfg = self.weather_cfg[kind]
        if kind == "fog":
            t_range = self._scale_range(*cfg["t_range"], 1.0, scale)
            return FogAug(t_range, cfg["airlight_rgb"])
        gamma_range = self._scale_range(*cfg["gamma_range"], 1.0, scale)
        brightness_range = self._scale_range(*cfg["brightness_range"], 1.0, scale)
        contrast_range = self._scale_range(*cfg["contrast_range"], 1.0, scale)
        return NightAug(gamma_range, brightness_range, contrast_range)

    def __call__(self, im, lb, rng, real_condition):
        pol = self.policy.get(real_condition)
        if pol is None:
            raise ValueError(f"condition_aware_weather không có policy cho real_condition={real_condition!r}")
        allowed = pol["allowed"]
        kind = allowed[int(rng.integers(len(allowed)))]
        scale = float(pol.get(f"{kind}_scale", 1.0))
        return self._scaled_aug(kind, scale)(im, lb, rng)


class RandomWeather:
    """Luôn áp DUY NHẤT một loại augmentation thời tiết trong các loại `enabled: true` của weather_cfg
    (chọn đều ngẫu nhiên mỗi lần gọi) -> dùng cho view "weather" của huấn luyện; view "clean" không gọi
    lớp này. Luôn áp (không có xác suất "giữ nguyên") để mỗi bước đều có một cặp view khác nhau cho
    consistency loss.

    weather_cfg ví dụ (xem configs/p1/train_p1_weather_consistency.yaml):
        fog: {enabled: true, t_range: [0.35, 0.8], airlight_rgb: [220, 220, 220]}
        night: {enabled: true, gamma_range: [1.4, 2.4], brightness_range: [0.35, 0.7], contrast_range: [0.55, 0.9]}
    """

    def __init__(self, weather_cfg):
        self.kinds = [k for k in ("fog", "night") if (weather_cfg.get(k) or {}).get("enabled", False)]
        if not self.kinds:
            raise ValueError("weather_cfg không có augmentation nào enabled")
        self.augs = {k: _build_aug(k, weather_cfg[k]) for k in self.kinds}

    def __call__(self, im, lb, rng):
        kind = self.kinds[int(rng.integers(len(self.kinds)))]
        return self.augs[kind](im, lb, rng)
