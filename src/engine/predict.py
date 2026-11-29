"""Dự đoán nhãn lúc eval (không cần checkpoint để test): third_party_ref/evaluate.py:155-172.

Quy trình: làm tròn kích thước đầu vào lên bội divisor -> mạng -> logits -> upsample bilinear về cỡ
nhãn gốc -> argmax. Nhãn không bị resize. align_corners lấy từ config (data.align_corners).
"""
import torch

from src.data.transforms import resize_for_model, upsample_logits


def resolve_eval_size(value):
    """data.eval_size -> input_size cho predict_labels. "native" -> None (kích thước gốc, làm tròn bội 32);
    [H, W] -> [H, W]. null/giá trị khác -> ValueError (eval_size phải được khai báo rõ)."""
    if isinstance(value, str) and value == "native":
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, int) and v > 0 for v in value):
        return [int(v) for v in value]
    raise ValueError(f"data.eval_size không hợp lệ: {value!r} (dùng 'native' hoặc [H, W])")


@torch.no_grad()
def predict_labels(net, imgs, out_size, data_cfg, input_size=None):
    """imgs [N,3,H,W] đã chuẩn hoá. Trả về nhãn dự đoán [N, *out_size] int64.

    input_size: [H,W] đưa vào mô hình (None = kích thước ảnh); luôn làm tròn lên bội eval_round_divisor."""
    ac = bool(data_cfg["align_corners"])
    x = resize_for_model(imgs, input_size, data_cfg["eval_round_divisor"], ac)
    out = net(x)
    if isinstance(out, (tuple, list)):  # BiSeNetV2 gốc: net(x)[0] là logits (evaluate.py:161)
        out = out[0]
    logits = upsample_logits(out, out_size, ac)
    return logits.argmax(dim=1)
