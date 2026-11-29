"""Transform ảnh + nhãn, bám theo third_party_ref/transform_cv2.py (CoinCheung/BiSeNet).

Ảnh vào là numpy uint8 [H, W, 3] thứ tự RGB; nhãn uint8 [H, W]. Mọi ngẫu nhiên lấy từ
`rng` (numpy Generator) do Dataset cung cấp, không dùng RNG toàn cục.
"""
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class RandomResizedCrop:
    """Scale ngẫu nhiên (nhân kích thước ảnh gốc), pad ảnh 0 / nhãn ignore, crop ngẫu nhiên.

    Bám theo transform_cv2.py:34-71. Ảnh: cv2.resize bilinear; nhãn: INTER_NEAREST.
    """

    def __init__(self, scale_range, crop_size, ignore_label=255):
        self.scale_range = tuple(scale_range)
        self.crop_size = tuple(crop_size)
        self.ignore_label = ignore_label

    def __call__(self, im, lb, rng):
        crop_h, crop_w = self.crop_size
        scale = rng.uniform(min(self.scale_range), max(self.scale_range))
        im_h, im_w = [math.ceil(el * scale) for el in im.shape[:2]]
        im = cv2.resize(im, (im_w, im_h))
        lb = cv2.resize(lb, (im_w, im_h), interpolation=cv2.INTER_NEAREST)
        if (im_h, im_w) == (crop_h, crop_w):
            return im, lb
        pad_h = (crop_h - im_h) // 2 + 1 if im_h < crop_h else 0
        pad_w = (crop_w - im_w) // 2 + 1 if im_w < crop_w else 0
        if pad_h > 0 or pad_w > 0:
            im = np.pad(im, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)))
            lb = np.pad(lb, ((pad_h, pad_h), (pad_w, pad_w)), "constant",
                        constant_values=self.ignore_label)
        im_h, im_w = im.shape[:2]
        sh, sw = rng.random(2)
        sh, sw = int(sh * (im_h - crop_h)), int(sw * (im_w - crop_w))
        return (im[sh:sh + crop_h, sw:sw + crop_w, :].copy(),
                lb[sh:sh + crop_h, sw:sw + crop_w].copy())


class RandomHorizontalFlip:
    """Lật ngang khi random < p (logic thẳng, khác logic đảo ở transform_cv2.py:81)."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, im, lb, rng):
        if rng.random() < self.p:
            return im[:, ::-1, :].copy(), lb[:, ::-1].copy()
        return im, lb


class ColorJitter:
    """Brightness / contrast / saturation, cùng công thức transform_cv2.py:92-137. Mặc định TẮT ở config."""

    def __init__(self, brightness=0.4, contrast=0.4, saturation=0.4):
        self.brightness = [max(1 - brightness, 0), 1 + brightness]
        self.contrast = [max(1 - contrast, 0), 1 + contrast]
        self.saturation = [max(1 - saturation, 0), 1 + saturation]

    def __call__(self, im, lb, rng):
        im = self._brightness(im, rng.uniform(*self.brightness))
        im = self._contrast(im, rng.uniform(*self.contrast))
        im = self._saturation(im, rng.uniform(*self.saturation))
        return im, lb

    @staticmethod
    def _saturation(im, rate):
        m = np.float32([[1 + 2 * rate, 1 - rate, 1 - rate],
                        [1 - rate, 1 + 2 * rate, 1 - rate],
                        [1 - rate, 1 - rate, 1 + 2 * rate]])
        out = np.matmul(im.reshape(-1, 3), m).reshape(im.shape) / 3
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def _brightness(im, rate):
        table = np.array([i * rate for i in range(256)]).clip(0, 255).astype(np.uint8)
        return table[im]

    @staticmethod
    def _contrast(im, rate):
        table = np.array([74 + (i - 74) * rate for i in range(256)]).clip(0, 255).astype(np.uint8)
        return table[im]


class ToTensor:
    """RGB uint8 -> float32 [3,H,W]: chia pixel_scale, rồi (x - mean) / std (transform_cv2.py:142-160).

    Nhãn -> int64 [H,W]."""

    def __init__(self, mean, std, pixel_scale=255.0):
        self.mean = torch.as_tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.as_tensor(std, dtype=torch.float32)[:, None, None]
        self.pixel_scale = float(pixel_scale)

    def __call__(self, im, lb, rng=None):
        t = torch.from_numpy(im.transpose(2, 0, 1).astype(np.float32).copy()).div_(self.pixel_scale)
        t = (t - self.mean) / self.std
        return t, torch.from_numpy(lb.astype(np.int64))


class TrainTransform:
    """Thứ tự như gốc (transform_cv2.py:177-186): crop -> hflip -> (jitter) -> ToTensor."""

    def __init__(self, data_cfg, ignore_label=255):
        self.steps = [RandomResizedCrop(data_cfg["scale_range"], data_cfg["crop_size"], ignore_label),
                      RandomHorizontalFlip(data_cfg["hflip_p"])]
        cj = data_cfg.get("color_jitter") or {}
        if cj.get("enabled", False):
            self.steps.append(ColorJitter(cj["brightness"], cj["contrast"], cj["saturation"]))
        self.to_tensor = ToTensor(data_cfg["mean"], data_cfg["std"], data_cfg["pixel_scale"])

    def __call__(self, im, lb, rng):
        for s in self.steps:
            im, lb = s(im, lb, rng)
        return self.to_tensor(im, lb)


class EvalTransform:
    """Như TransformationVal (transform_cv2.py:193-199): chỉ ToTensor, không crop, không resize."""

    def __init__(self, data_cfg):
        self.to_tensor = ToTensor(data_cfg["mean"], data_cfg["std"], data_cfg["pixel_scale"])

    def __call__(self, im, lb, rng=None):
        return self.to_tensor(im, lb)


# ---- Bước đưa vào mô hình lúc eval (evaluate.py:28-29, 155-158) ----

def round_up_size(size, divisor=32):
    """Làm tròn từng chiều lên bội của divisor (evaluate.py:28-29)."""
    return [math.ceil(el / divisor) * divisor for el in size]


def resize_for_model(imgs, size=None, divisor=32, align_corners=True):
    """imgs [N,3,H,W] -> bilinear về `size` (mặc định: kích thước hiện tại làm tròn bội divisor)."""
    h, w = imgs.shape[2:]
    new = list(size) if size is not None else (h, w)
    new = round_up_size(new, divisor)
    return F.interpolate(imgs, size=new, mode="bilinear", align_corners=align_corners)


def upsample_logits(logits, size, align_corners=True):
    """Logits [N,C,h,w] -> bilinear về cỡ nhãn gốc (evaluate.py:162-163)."""
    return F.interpolate(logits, size=tuple(size), mode="bilinear", align_corners=align_corners)
