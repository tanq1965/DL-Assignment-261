import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_confusion as ac  # noqa: E402


def test_analyze_small_matrix():
    m = np.zeros((19, 19), dtype=np.int64)
    m[0, 0], m[0, 1] = 8, 2      # lớp 0: 10 px, TP 8
    m[1, 1], m[1, 0] = 4, 1      # lớp 1: 5 px, TP 4
    m[2, 0] = 0                  # lớp 2: không có nhãn, không FP -> nan
    m[3, 3] = 0
    m[0, 5] = 3                  # lớp 5: không có nhãn thật nhưng FP = 3 -> IoU 0
    r = ac.analyze({"total": m})["total"]
    assert r["support"][0] == 13 and r["support"][1] == 5 and r["support"][5] == 0
    assert r["fp"][0] == 1 and r["fp"][1] == 2 and r["fp"][5] == 3
    assert r["iou"][0] == pytest.approx(8 / (8 + 1 + 5)) and r["iou"][1] == pytest.approx(4 / (4 + 2 + 1))
    assert r["iou"][5] == 0.0 and r["iou"][2] != r["iou"][2]
    assert r["n_classes_in_mean"] == 3 and r["n_classes_support"] == 2
    assert r["miou_support_only"] == pytest.approx((r["iou"][0] + r["iou"][1]) / 2)
    assert r["miou_all"] == pytest.approx((r["iou"][0] + r["iou"][1] + 0.0) / 3)
    assert 5 in r["classes_zero_support"] and 0 not in r["classes_zero_support"]
    assert sum(r["pct"]) == pytest.approx(100.0)


def test_markdown_marks_zero_support():
    m = np.zeros((19, 19), dtype=np.int64)
    m[0, 0] = 10
    res = ac.analyze({c: m for c in ac.COLS})
    md = ac.to_markdown(res, "x.json", "abc")
    assert "post-hoc" in md.lower() and "KHÔNG thay chỉ số chính" in md and "⚠" in md


def test_real_metrics_consistent_if_available():
    p = ROOT / "runs" / "eval_b0_acdc_valid_20261127_235527" / "metrics.json"
    if not p.exists():
        pytest.skip("không có runs/eval_b0_acdc_valid_20261127_235527 (runs/ bị ignore, chỉ có trên máy A)")
    mt = json.loads(p.read_text(encoding="utf-8"))
    res = ac.analyze(ac.load_mats(mt))
    assert res["total"]["total_labeled_pixels"] == sum(res[c]["total_labeled_pixels"] for c in ac.COLS[1:])
    for k in range(19):
        assert res["total"]["support"][k] == sum(res[c]["support"][k] for c in ac.COLS[1:])
        assert res["total"]["fp"][k] == sum(res[c]["fp"][k] for c in ac.COLS[1:])
    assert res["total"]["miou_all"] == pytest.approx(mt["miou"], abs=1e-9)
    for c in ac.COLS[1:]:
        assert res[c]["miou_all"] == pytest.approx(mt["per_condition"][c]["miou"], abs=1e-9)
