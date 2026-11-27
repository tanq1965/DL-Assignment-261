import math

import torch

from src.engine.metrics import ConfusionMatrix


def _cm(n, preds, labels):
    cm = ConfusionMatrix(n, 255)
    cm.update(torch.tensor(preds), torch.tensor(labels))
    return cm


def test_hand_computed():
    # (nhãn, dự đoán): (0,0) (0,1) (1,1) (1,1) (2,0); điểm nhãn 255 bị bỏ
    cm = _cm(3, [0, 1, 1, 1, 0, 2], [0, 0, 1, 1, 2, 255])
    assert cm.mat.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]
    r = cm.compute()
    assert math.isclose(r["iou"][0], 1 / 3) and math.isclose(r["iou"][1], 2 / 3) and r["iou"][2] == 0
    assert math.isclose(r["miou"], 1 / 3) and r["n_classes_in_mean"] == 3
    # công thức "+1" của repo gốc cho kết quả khác
    m = cm.mat.double()
    tp = m.diag(); fp = m.sum(0) - tp; fn = m.sum(1) - tp
    plus1 = (tp / (tp + fp + fn + 1)).mean().item()
    assert math.isclose(plus1, 0.25) and not math.isclose(plus1, r["miou"])


def test_absent_class_not_in_mean():
    r = _cm(4, [0, 1, 1], [0, 1, 0]).compute()  # lớp 2, 3 vắng mặt
    assert math.isnan(r["iou"][2]) and math.isnan(r["iou"][3])
    assert r["n_classes_in_mean"] == 2
    assert math.isclose(r["miou"], (0.5 + 0.5) / 2)


def test_accumulate_over_batches():
    p, l = [0, 1, 2, 2, 1, 0], [0, 1, 1, 2, 2, 0]
    one = _cm(3, p, l)
    two = ConfusionMatrix(3)
    two.update(torch.tensor(p[:3]), torch.tensor(l[:3]))
    two.update(torch.tensor(p[3:]), torch.tensor(l[3:]))
    assert one.mat.tolist() == two.mat.tolist()
    assert one.compute()["miou"] == two.compute()["miou"]


def test_out_of_range_raises():
    import pytest
    with pytest.raises(ValueError):
        _cm(3, [5], [0])
