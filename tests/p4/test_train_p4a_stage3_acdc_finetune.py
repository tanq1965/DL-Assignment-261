import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "p1"))
sys.path.insert(0, str(ROOT / "scripts" / "p4"))
import train_p4a_stage3_acdc_finetune as st3  # noqa: E402


def test_resolve_init_ckpt_rejects_placeholder():
    with pytest.raises(SystemExit):
        st3.resolve_init_ckpt({"init_ckpt": "CHUA_CHON"})


def test_resolve_init_ckpt_rejects_missing_file():
    with pytest.raises(SystemExit):
        st3.resolve_init_ckpt({"init_ckpt": "runs/does_not_exist/model_final.pt"})


def test_resolve_init_ckpt_accepts_existing_file(tmp_path, monkeypatch):
    ckpt = tmp_path / "model_epoch10.pt"
    ckpt.write_bytes(b"fake")
    monkeypatch.setattr(st3, "ROOT", tmp_path)
    resolved = st3.resolve_init_ckpt({"init_ckpt": "model_epoch10.pt"})
    assert resolved == ckpt
