"""Dataset ACDC trả CẶP view (clean, weather) cùng một nhãn, cho method P (Person B): weather-aug +
consistency loss. Dùng splits/acdc_train.txt (ACDC train của nhóm, CÓ nhãn, xem docs/HANDOFF.md).

Tái dùng guard/IO của A (check_test_guard, _imread, gt_path_for) -> KHÔNG sửa src/data/acdc_dataset.py
hay src/data/transforms.py (file chung, đổi qua PR theo docs/HANDOFF.md §7). Cả hai view dùng CHUNG một
crop + flip (gọi RandomResizedCrop rồi RandomHorizontalFlip đúng MỘT lần) để thẳng hàng pixel-pixel ->
consistency loss so sánh đúng cùng vị trí; nhãn chỉ có một bản vì hình học của hai view giống nhau.
Weather aug (FogAug/NightAug, src/data/p1/weather_aug.py) chỉ đổi màu/độ sáng, không đổi nhãn.
"""
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset

from src.data.acdc_dataset import _imread, check_test_guard
from src.data.acdc_listing import gt_path_for, parse_rgb
from src.data.transforms import ColorJitter, RandomHorizontalFlip, RandomResizedCrop, ToTensor
from src.data.p1.weather_aug import ConditionAwareWeather, RandomWeather


class ACDCWeatherConsistencyDataset(Dataset):
    def __init__(self, root, list_path, data_cfg, weather_cfg, seed=42, ignore_label=255):
        self.root = Path(root)
        self.ignore_label = ignore_label
        with open(list_path, encoding="utf-8") as f:
            self.rgb_paths = [l.strip() for l in f if l.strip()]
        check_test_guard(self.root, Path(list_path).name, self.rgb_paths, allow_test=False)
        self.rgb_paths = [p.replace("\\", "/") for p in self.rgb_paths]

        self.crop = RandomResizedCrop(data_cfg["scale_range"], data_cfg["crop_size"], ignore_label)
        self.flip = RandomHorizontalFlip(data_cfg["hflip_p"])
        cj = data_cfg.get("color_jitter") or {}
        self.color_jitter = (ColorJitter(cj["brightness"], cj["contrast"], cj["saturation"])
                              if cj.get("enabled", False) else None)
        self.weather = RandomWeather(weather_cfg)
        self.to_tensor = ToTensor(data_cfg["mean"], data_cfg["std"], data_cfg["pixel_scale"])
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

        im_geo, lb_geo = self.crop(im, lb, self.rng)
        im_geo, lb_geo = self.flip(im_geo, lb_geo, self.rng)

        im_clean = im_geo
        if self.color_jitter is not None:
            im_clean, _ = self.color_jitter(im_clean, lb_geo, self.rng)
        im_weather, _ = self.weather(im_geo.copy(), lb_geo, self.rng)

        x_clean, y = self.to_tensor(im_clean, lb_geo)
        x_weather, _ = self.to_tensor(im_weather, lb_geo)
        return x_clean, x_weather, y


class ACDCConditionAwareWeatherDataset(ACDCWeatherConsistencyDataset):
    """Giống ACDCWeatherConsistencyDataset, nhưng view "weather" dùng ConditionAwareWeather (biết
    real_condition — điều kiện thật fog/night/rain/snow của từng ảnh, qua parse_rgb) thay vì
    RandomWeather (không biết điều kiện gốc, có thể chồng synthetic cùng loại lên ảnh đã THẬT thuộc
    loại đó). Tái dùng toàn bộ crop/flip/color_jitter/to_tensor của lớp cha; chỉ đổi cách dựng
    self.weather (__init__) và cách gọi nó (__getitem__, cần truyền thêm real_condition)."""

    def __init__(self, root, list_path, data_cfg, weather_cfg, condition_policy, seed=42, ignore_label=255):
        super().__init__(root, list_path, data_cfg, weather_cfg, seed=seed, ignore_label=ignore_label)
        self.weather = ConditionAwareWeather(weather_cfg, condition_policy)

    def __getitem__(self, idx):
        rel = self.rgb_paths[idx]
        real_condition = parse_rgb(rel)["cond"]
        im = _imread(self.root / rel, cv2.IMREAD_COLOR)[:, :, ::-1].copy()  # BGR -> RGB
        lb = _imread(self.root / gt_path_for(rel), cv2.IMREAD_GRAYSCALE)
        assert im.shape[:2] == lb.shape[:2], rel

        im_geo, lb_geo = self.crop(im, lb, self.rng)
        im_geo, lb_geo = self.flip(im_geo, lb_geo, self.rng)

        im_clean = im_geo
        if self.color_jitter is not None:
            im_clean, _ = self.color_jitter(im_clean, lb_geo, self.rng)
        im_weather, _ = self.weather(im_geo.copy(), lb_geo, self.rng, real_condition)

        x_clean, y = self.to_tensor(im_clean, lb_geo)
        x_weather, _ = self.to_tensor(im_weather, lb_geo)
        return x_clean, x_weather, y
