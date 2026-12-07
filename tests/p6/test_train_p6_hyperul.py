import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "p5"))
sys.path.insert(0, str(ROOT / "scripts" / "p6"))
import train_p6_hyperul as p6  # noqa: E402


def test_resolve_init_ckpt_rejects_placeholder():
    with pytest.raises(SystemExit):
        p6.resolve_init_ckpt({"init_ckpt": "CHUA_CHON"})


def test_resolve_init_ckpt_rejects_missing_file():
    with pytest.raises(SystemExit):
        p6.resolve_init_ckpt({"init_ckpt": "runs/does_not_exist/model_final.pt"})


def test_resolve_init_ckpt_accepts_existing_file(tmp_path, monkeypatch):
    ckpt = tmp_path / "model_epoch10.pt"
    ckpt.write_bytes(b"fake")
    monkeypatch.setattr(p6, "ROOT", tmp_path)
    resolved = p6.resolve_init_ckpt({"init_ckpt": "model_epoch10.pt"})
    assert resolved == ckpt


def _fake_logger():
    lines = []
    return lines, lines.append


def test_verify_init_ckpt_matches_p5_passes_when_sha_equal(tmp_path, monkeypatch):
    ckpt = tmp_path / "shared.pt"
    ckpt.write_bytes(b"same-bytes")
    p5_cfg = tmp_path / "p5.yaml"
    p5_cfg.write_text(f"init_ckpt: {ckpt.as_posix()}\n", encoding="utf-8")
    monkeypatch.setattr(p6, "P5_CONFIG_PATH", p5_cfg)
    lines, log = _fake_logger()
    sha = p6.sha256_file(ckpt)
    p6.verify_init_ckpt_matches_p5(ckpt, sha, log)
    assert any("KHỚP" in l for l in lines)


def test_verify_init_ckpt_matches_p5_raises_when_sha_differs(tmp_path, monkeypatch):
    p6_ckpt = tmp_path / "p6_init.pt"
    p6_ckpt.write_bytes(b"p6-bytes")
    p5_ckpt = tmp_path / "p5_init.pt"
    p5_ckpt.write_bytes(b"different-p5-bytes")
    p5_cfg = tmp_path / "p5.yaml"
    p5_cfg.write_text(f"init_ckpt: {p5_ckpt.as_posix()}\n", encoding="utf-8")
    monkeypatch.setattr(p6, "P5_CONFIG_PATH", p5_cfg)
    _, log = _fake_logger()
    sha = p6.sha256_file(p6_ckpt)
    with pytest.raises(SystemExit):
        p6.verify_init_ckpt_matches_p5(p6_ckpt, sha, log)


def test_verify_init_ckpt_matches_p5_warns_when_p5_config_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(p6, "P5_CONFIG_PATH", tmp_path / "does_not_exist.yaml")
    lines, log = _fake_logger()
    p6.verify_init_ckpt_matches_p5(tmp_path / "whatever.pt", "deadbeef", log)
    assert any("CẢNH BÁO" in l for l in lines)


def test_config_matches_p5_init_ckpt_at_rest():
    """Kiểm tĩnh (không cần GPU): init_ckpt khai trong configs/p6/train_p6_hyperul.yaml PHẢI khớp
    sha256 với init_ckpt của configs/p5/train_p5_semantic_unfreeze.yaml NGAY TẠI THỜI ĐIỂM COMMIT (bổ
    sung cho kiểm tra runtime trong main(), để lỗi lộ ra ngay ở `pytest`, không cần chạy script).
    REVISED 2026-12-07: đối chiếu với P5 (không phải P4a) vì P6 giờ mở rộng P5 — xem docs/P6_PLAN.md."""
    p6_ec = p6.load_config(ROOT / "configs" / "p6" / "train_p6_hyperul.yaml")
    p5_ec = p6.load_config(p6.P5_CONFIG_PATH)
    p6_ckpt = ROOT / p6_ec["init_ckpt"]
    p5_ckpt = ROOT / p5_ec["init_ckpt"]
    if not (p6_ckpt.is_file() and p5_ckpt.is_file()):
        pytest.skip("checkpoint Stage 2 chưa có trên máy này (bị gitignore)")
    assert p6.sha256_file(p6_ckpt) == p6.sha256_file(p5_ckpt)


def test_config_uses_p5_two_group_lr_not_single_lr():
    """P6 REVISED dùng 2 param group (lr_semantic/lr_head) giống P5, KHÔNG dùng field `lr` đơn của
    thiết kế P4a-baseline ban đầu."""
    ec = p6.load_config(ROOT / "configs" / "p6" / "train_p6_hyperul.yaml")
    assert "lr_semantic" in ec and "lr_head" in ec
    assert "lr" not in ec


def test_config_epochs_matches_p5_20_not_p5_40():
    """P6 phải dùng epochs=20 để so sánh có kiểm soát với P5-20 (cùng training budget), KHÔNG dùng
    epochs=40 của bản P5 chạy thêm (P5-40 chỉ là tham chiếu, không phải baseline cho P6)."""
    ec = p6.load_config(ROOT / "configs" / "p6" / "train_p6_hyperul.yaml")
    assert ec["epochs"] == 20


def test_main_reuses_p5_freeze_and_param_group_functions():
    """P6 PHẢI tái dùng đúng các hàm freeze/optimizer của P5 (không viết lại độc lập) — kiểm tra bằng
    identity (is), không chỉ bằng tên, để chắc chắn không có bản copy-paste lệch sau này."""
    import train_p5_semantic_unfreeze as p5
    assert p6.freeze_for_p5 is p5.freeze_for_p5
    assert p6.build_param_groups is p5.build_param_groups
    assert p6.param_counts is p5.param_counts
    assert p6.trainable_param_counts is p5.trainable_param_counts
    assert p6.FROZEN_PARAM_BRANCHES == p5.FROZEN_PARAM_BRANCHES == ("detail",)
    assert p6.BN_FROZEN_BRANCHES == p5.BN_FROZEN_BRANCHES == ("detail", "segment")
