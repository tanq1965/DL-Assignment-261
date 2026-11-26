import random

import numpy as np
import torch

from src.engine.logger import RunLogger
from src.engine.seed import set_seed


def _draw():
    return random.random(), float(np.random.rand()), torch.rand(3).tolist()


def test_set_seed_repeatable():
    set_seed(123)
    a = _draw()
    set_seed(123)
    b = _draw()
    assert a == b
    set_seed(124)
    assert _draw() != a


def test_run_logger(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("seed: 1\n", encoding="utf-8")
    lg = RunLogger(tmp_path / "runs", "t", cfg, seed=1)
    lg.log("xin chào")
    lg.save_metrics({"miou": 0.5})
    d = tmp_path / "runs" / "t"
    assert (d / "config.yaml").exists()
    assert "xin chào" in (d / "log.txt").read_text(encoding="utf-8")
    assert (d / "metrics.json").exists()
