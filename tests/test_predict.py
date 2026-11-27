from pathlib import Path

import torch
import torch.nn as nn

from src.data.transforms import resize_for_model
from src.engine.config import load_config
from src.engine.predict import predict_labels

DATA = load_config(Path(__file__).resolve().parents[1] / "configs" / "base.yaml")["data"]


class FakeNet(nn.Module):
    """Trả logits [B,19,h/8,w/8]; ghi lại kích thước đầu vào. const_class: logits hằng theo lớp."""

    def __init__(self, const_class=None):
        super().__init__()
        self.const_class, self.seen = const_class, None

    def forward(self, x):
        self.seen = tuple(x.shape)
        b, _, h, w = x.shape
        out = torch.zeros(b, 19, max(h // 8, 1), max(w // 8, 1))
        if self.const_class is not None:
            out[:, self.const_class] = 5.0
        return (out,)  # tuple như net(x) của repo gốc


def test_input_rounded_to_multiple_of_32():
    net = FakeNet(3)
    predict_labels(net, torch.zeros(1, 3, 1080, 1920), (1080, 1920), DATA)
    assert net.seen == (1, 3, 1088, 1920)  # 1080 -> 1088, 1920 giữ nguyên


def test_small_input_rounded_up():
    net = FakeNet(0)
    predict_labels(net, torch.zeros(2, 3, 20, 33), (20, 33), DATA)
    assert net.seen == (2, 3, 32, 64)


def test_output_shape_full_label_size_no_label_resize():
    net = FakeNet(7)
    pred = predict_labels(net, torch.zeros(1, 3, 1080, 1920), (1080, 1920), DATA)
    assert pred.shape == (1, 1080, 1920) and pred.dtype == torch.int64


def test_constant_logits_give_that_class_everywhere():
    for k in (0, 7, 18):
        pred = predict_labels(FakeNet(k), torch.randn(1, 3, 1080, 1920), (1080, 1920), DATA)
        assert (pred == k).all()


def test_roundtrip_flat_image_unchanged():
    x = torch.full((1, 3, 1080, 1920), 0.37)
    up = resize_for_model(x, None, 32, DATA["align_corners"])
    assert up.shape[2:] == (1088, 1920)
    back = torch.nn.functional.interpolate(up, size=(1080, 1920), mode="bilinear",
                                           align_corners=DATA["align_corners"])
    assert torch.allclose(back, x, atol=1e-6)


def test_align_corners_from_config():
    assert DATA["align_corners"] is True
