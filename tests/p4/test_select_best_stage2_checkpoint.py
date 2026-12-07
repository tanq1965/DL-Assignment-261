import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "p4"))
import select_best_stage2_checkpoint as sel  # noqa: E402


def _write_metrics(tmp_path, name, miou, pixel_acc, model_ckpt, dataset="acdc_valid"):
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"dataset": dataset, "model_ckpt": model_ckpt,
                             "model_ckpt_sha256": f"sha-{name}", "miou": miou, "pixel_acc": pixel_acc}),
                 encoding="utf-8")
    return p


def test_pick_best_chooses_max_miou(tmp_path):
    paths = [
        _write_metrics(tmp_path, "a/metrics.json", 0.28, 0.60, "runs/a/model_epoch5.pt"),
        _write_metrics(tmp_path, "b/metrics.json", 0.36, 0.80, "runs/b/model_epoch10.pt"),
        _write_metrics(tmp_path, "c/metrics.json", 0.33, 0.75, "runs/c/model_final.pt"),
    ]
    entries = sel.load_entries(paths)
    best = sel.pick_best(entries)
    assert best["model_ckpt"] == "runs/b/model_epoch10.pt"
    assert best["miou"] == pytest.approx(0.36)


def test_load_entries_rejects_wrong_dataset(tmp_path):
    p = _write_metrics(tmp_path, "metrics.json", 0.74, 0.95, "runs/x/model_final.pt", dataset="cityscapes_val")
    with pytest.raises(SystemExit):
        sel.load_entries([p])


def test_pick_best_empty_raises():
    with pytest.raises(SystemExit):
        sel.pick_best([])
