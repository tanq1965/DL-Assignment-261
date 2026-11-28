from pathlib import Path

from src.engine.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_base_config():
    cfg = load_config(ROOT / "configs" / "base.yaml")
    assert cfg["num_classes"] == 19
    assert cfg["ignore_label"] == 255
    assert isinstance(cfg["seed"], int)


def test_paths_configs():
    assert "acdc_raw_dir" in load_config(ROOT / "configs" / "paths_local.example.yaml")
    assert "cityscapes_raw_dir" in load_config(ROOT / "configs" / "paths_colab.yaml")
