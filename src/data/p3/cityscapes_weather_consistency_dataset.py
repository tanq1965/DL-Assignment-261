"""Dataset Cityscapes train trả CẶP view (clean, weather) cùng một nhãn, cho method P3 (Person B):
weather-aug + consistency loss trên domain NGUỒN (Cityscapes) — xem scripts/p3/.

Khác ACDCWeatherConsistencyDataset (src/data/p1/weather_consistency_dataset.py): Cityscapes train không
có domain shift thật (ảnh "sạch"), nên không có khái niệm real_condition — chỉ dùng RandomWeather (luôn
áp một loại augmentation ngẫu nhiên), không có biến thể ConditionAwareWeather. Nhãn đọc từ labelIds thô
(gtFine), ánh xạ sang trainId bằng build_lut (giống CityscapesTrain/CityscapesVal), khác ACDC vốn đã có
nhãn trainId sẵn.

Cả hai view dùng CHUNG một crop + flip (gọi RandomResizedCrop rồi RandomHorizontalFlip đúng MỘT lần) để
thẳng hàng pixel-pixel -> consistency loss so sánh đúng cùng vị trí; nhãn chỉ có một bản vì hình học của
hai view giống nhau. Weather aug (FogAug/NightAug, src/data/p1/weather_aug.py) chỉ đổi màu/độ sáng,
không đổi nhãn.
"""
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset

from src.data.acdc_dataset import _imread
from src.data.cityscapes_labels import build_lut
from src.data.cityscapes_train import check_cityscapes_train_path, gt_path_for_cityscapes_train
from src.data.transforms import ColorJitter, RandomHorizontalFlip, RandomResizedCrop, ToTensor
from src.data.p1.weather_aug import RandomWeather


class CityscapesWeatherConsistencyDataset(Dataset):
    def __init__(self, root, list_path, data_cfg, weather_cfg, seed=42, ignore_label=255):
        self.root = Path(root)
        self.ignore_label = ignore_label
        with open(list_path, encoding="utf-8") as f:
            self.rgb_paths = [check_cityscapes_train_path(l.strip()) for l in f if l.strip()]
        self.lut = build_lut(ignore_label)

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
        raw = _imread(self.root / gt_path_for_cityscapes_train(rel), cv2.IMREAD_GRAYSCALE)
        assert im.shape[:2] == raw.shape[:2], rel
        lb = self.lut[raw]

        im_geo, lb_geo = self.crop(im, lb, self.rng)
        im_geo, lb_geo = self.flip(im_geo, lb_geo, self.rng)

        im_clean = im_geo
        if self.color_jitter is not None:
            im_clean, _ = self.color_jitter(im_clean, lb_geo, self.rng)
        im_weather, _ = self.weather(im_geo.copy(), lb_geo, self.rng)

        x_clean, y = self.to_tensor(im_clean, lb_geo)
        x_weather, _ = self.to_tensor(im_weather, lb_geo)
        return x_clean, x_weather, y
