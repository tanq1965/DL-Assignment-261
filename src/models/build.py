"""Dựng BiSeNetV2 (bản gốc, không sửa) và nạp checkpoint.

BiSeNetV2.__init__ -> init_weights -> load_pretrain gọi modelzoo.load_url (tải backbone từ mạng,
bisenetv2.py:364-368). build_model vô hiệu việc đó TẠM THỜI (load_url trả {}), khôi phục trong
finally; trọng số khởi tạo sau đó bị checkpoint ghi đè.
"""
import logging
import re

import torch

from src.models import bisenetv2 as _bv2

AUX_RE = re.compile(r"^aux(2|3|4|5_4)\.")  # bisenetv2.py:325-328


DEFAULT_HEAD_MID_CHAN = 256  # bisenetv2.py:323 (code master)


def build_model(n_classes=19, aux_mode="train", head_mid_chan=DEFAULT_HEAD_MID_CHAN):
    """head_mid_chan: checkpoint release 0.0.0 có head 1024; code master là 256 (bisenetv2.py:323).
    Nếu khác 256 thì thay model.head bằng SegmentHead của file vendor (file vendor không bị sửa)."""
    orig = _bv2.modelzoo.load_url
    _bv2.modelzoo.load_url = lambda *a, **k: {}
    try:
        model = _bv2.BiSeNetV2(n_classes, aux_mode=aux_mode)
    finally:
        _bv2.modelzoo.load_url = orig
    if head_mid_chan != DEFAULT_HEAD_MID_CHAN:
        model.head = _bv2.SegmentHead(128, head_mid_chan, n_classes, up_factor=8, aux=False)
        logging.getLogger(__name__).info(
            "build_model: thay model.head bang SegmentHead(128, %d, %d, up_factor=8, aux=False) (mac dinh %d)",
            head_mid_chan, n_classes, DEFAULT_HEAD_MID_CHAN)
    model.head_mid_chan = head_mid_chan
    return model


def classify_keys(keys):
    """Tách khoá thành (khoá của đầu phụ aux2/aux3/aux4/aux5_4, khoá khác)."""
    aux = [k for k in keys if AUX_RE.match(k)]
    other = [k for k in keys if not AUX_RE.match(k)]
    return aux, other


def load_pretrained(model, path, strict=True):
    """Nạp state_dict (weights_only=True). Trả về báo cáo missing/unexpected, phân loại aux.

    strict=True: lỗi (RuntimeError) nếu còn missing hoặc unexpected, như evaluate.py:413."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    res = model.load_state_dict(sd, strict=False)
    missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
    aux_unexp, other_unexp = classify_keys(unexpected)
    report = {"n_keys_checkpoint": len(sd), "missing": missing, "unexpected": unexpected,
              "unexpected_aux": aux_unexp, "unexpected_non_aux": other_unexp}
    if strict and (missing or unexpected):
        raise RuntimeError(f"load_state_dict strict thất bại: missing={missing[:5]} unexpected={unexpected[:5]}")
    return report


def load_eval_model(path, n_classes=19, head_mid_chan=DEFAULT_HEAD_MID_CHAN):
    """Như repo gốc (evaluate.py:303-306, 412-413): dựng aux_mode='train', nạp strict,
    rồi đặt aux_mode='eval' và model.eval()."""
    net = build_model(n_classes, "train", head_mid_chan)
    load_pretrained(net, path, strict=True)
    net.aux_mode = "eval"
    net.eval()
    return net
