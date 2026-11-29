import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_checkpoint as C  # noqa: E402
from src.engine.logger import RunLogger  # noqa: E402

BASE = ROOT / "configs" / "base.yaml"
PRIOR = {"A1": {"ok": True, "n_keys_checkpoint": 383}, "A2": {"ok": True}}


def make_logger(tmp_path):
    return RunLogger(tmp_path / "runs", "check_checkpoint_test", BASE, 42)


def read_metrics(lg):
    return json.loads(lg.metrics_path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("kind", ["missing", "empty", "rgb_anon_without_png"])
def test_no_sample_images_stops_with_error_and_nonzero_exit(tmp_path, kind):
    sample = tmp_path / "data_sample"
    if kind == "empty":
        sample.mkdir()
    elif kind == "rgb_anon_without_png":
        (sample / "rgb_anon" / "fog" / "train" / "S").mkdir(parents=True)
        (sample / "rgb_anon" / "fog" / "train" / "S" / "ghi_chu.txt").write_text("x", encoding="utf-8")
    lg = make_logger(tmp_path)
    metrics = json.loads(json.dumps(PRIOR))
    with pytest.raises(SystemExit) as e:
        C.sample_images_or_stop(sample, tmp_path / "list.txt", lg, metrics)
    assert e.value.code == 2                      # mã thoát khác 0, không phải ZeroDivisionError
    saved = read_metrics(lg)
    assert "data_sample/" in saved["B"]["error"] and "pack_subsets.py --dataset acdc" in saved["B"]["error"]
    assert saved["A1"] == PRIOR["A1"] and saved["A2"] == PRIOR["A2"]   # kết quả A1/A2 được giữ
    assert "DỪNG" in lg.log_path.read_text(encoding="utf-8")


def test_stop_exit_code_seen_by_the_operating_system(tmp_path):
    code = ("import sys, json; sys.path.insert(0, sys.argv[1] + '/scripts'); sys.path.insert(0, sys.argv[1]);"
            "from pathlib import Path; import check_checkpoint as C; from src.engine.logger import RunLogger;"
            "lg = RunLogger(Path(sys.argv[2]) / 'runs', 'x', Path(sys.argv[1]) / 'configs' / 'base.yaml', 42);"
            "C.sample_images_or_stop(Path(sys.argv[2]) / 'khong_co', Path(sys.argv[2]) / 'l.txt', lg, {'A1': {'ok': True}})")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", code, str(ROOT), str(tmp_path)], capture_output=True, text=True,
                       encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=120)
    assert r.returncode == 2 and "data_sample/" in r.stderr and "ZeroDivisionError" not in r.stderr
    saved = json.loads((tmp_path / "runs" / "x" / "metrics.json").read_text(encoding="utf-8"))
    assert "data_sample/" in saved["B"]["error"] and saved["A1"] == {"ok": True}


def test_with_images_returns_relative_paths_and_writes_list(tmp_path):
    sample = tmp_path / "data_sample"
    d = sample / "rgb_anon" / "fog" / "train" / "GOPR0001"
    d.mkdir(parents=True)
    cv2.imwrite(str(d / "GOPR0001_frame_000001_rgb_anon.png"), np.zeros((4, 4, 3), np.uint8))
    lg = make_logger(tmp_path)
    metrics = {}
    rel = C.sample_images_or_stop(sample, tmp_path / "list.txt", lg, metrics)
    assert rel == ["rgb_anon/fog/train/GOPR0001/GOPR0001_frame_000001_rgb_anon.png"]
    assert (tmp_path / "list.txt").read_text(encoding="utf-8").split() == rel
    assert metrics == {} and not lg.metrics_path.exists()   # không ghi gì khi có ảnh
