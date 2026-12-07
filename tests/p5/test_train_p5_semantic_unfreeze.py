import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "p5"))
import train_p5_semantic_unfreeze as p5  # noqa: E402

from src.engine.p1.losses import ce_main_plus_aux  # noqa: E402
from src.models.build import build_model  # noqa: E402


def test_resolve_init_ckpt_rejects_placeholder():
    with pytest.raises(SystemExit):
        p5.resolve_init_ckpt({"init_ckpt": "CHUA_CHON"})


def test_resolve_init_ckpt_rejects_missing_file():
    with pytest.raises(SystemExit):
        p5.resolve_init_ckpt({"init_ckpt": "runs/does_not_exist/model_final.pt"})


def test_resolve_init_ckpt_accepts_existing_file(tmp_path, monkeypatch):
    ckpt = tmp_path / "model_epoch10.pt"
    ckpt.write_bytes(b"fake")
    monkeypatch.setattr(p5, "ROOT", tmp_path)
    resolved = p5.resolve_init_ckpt({"init_ckpt": "model_epoch10.pt"})
    assert resolved == ckpt


def _fake_logger():
    lines = []
    return lines, lines.append


def test_verify_init_ckpt_matches_p4a_passes_when_sha_equal(tmp_path, monkeypatch):
    ckpt = tmp_path / "shared.pt"
    ckpt.write_bytes(b"same-bytes")
    p4a_cfg = tmp_path / "p4a.yaml"
    p4a_cfg.write_text(f"init_ckpt: {ckpt.as_posix()}\n", encoding="utf-8")
    monkeypatch.setattr(p5, "P4A_CONFIG_PATH", p4a_cfg)
    monkeypatch.setattr(p5, "ROOT", Path("/"))  # init_ckpt passed below already absolute
    lines, log = _fake_logger()
    sha = p5.sha256_file(ckpt)
    p5.verify_init_ckpt_matches_p4a(ckpt, sha, log)
    assert any("KHỚP" in l for l in lines)


def test_verify_init_ckpt_matches_p4a_raises_when_sha_differs(tmp_path, monkeypatch):
    p5_ckpt = tmp_path / "p5_init.pt"
    p5_ckpt.write_bytes(b"p5-bytes")
    p4a_ckpt = tmp_path / "p4a_init.pt"
    p4a_ckpt.write_bytes(b"different-p4a-bytes")
    p4a_cfg = tmp_path / "p4a.yaml"
    p4a_cfg.write_text(f"init_ckpt: {p4a_ckpt.as_posix()}\n", encoding="utf-8")
    monkeypatch.setattr(p5, "P4A_CONFIG_PATH", p4a_cfg)
    monkeypatch.setattr(p5, "ROOT", Path("/"))
    _, log = _fake_logger()
    sha = p5.sha256_file(p5_ckpt)
    with pytest.raises(SystemExit):
        p5.verify_init_ckpt_matches_p4a(p5_ckpt, sha, log)


def test_verify_init_ckpt_matches_p4a_warns_when_p4a_config_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(p5, "P4A_CONFIG_PATH", tmp_path / "does_not_exist.yaml")
    lines, log = _fake_logger()
    p5.verify_init_ckpt_matches_p4a(tmp_path / "whatever.pt", "deadbeef", log)
    assert any("CẢNH BÁO" in l for l in lines)


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    model = build_model(19, "train", 256)
    p5.freeze_for_p5(model)
    return model


def test_freeze_for_p5_requires_grad_per_branch(tiny_model):
    model = tiny_model
    assert all(not p.requires_grad for p in model.detail.parameters())
    for name in ("segment", "bga", "head", "aux2", "aux3", "aux4", "aux5_4"):
        params = list(getattr(model, name).parameters())
        assert params and all(p.requires_grad for p in params), name


def test_freeze_for_p5_sets_bn_eval_on_backbone_branches_only(tiny_model):
    model = tiny_model
    assert model.training is True
    assert model.detail.training is False
    assert model.segment.training is False
    assert model.bga.training is True
    assert model.head.training is True


def test_re_freeze_bn_restores_after_accidental_model_train_call(tiny_model):
    model = tiny_model
    model.train()  # mô phỏng gọi model.train() thêm (vô tình) -> xoá đông cứng BN
    assert model.detail.training is True and model.segment.training is True
    p5.re_freeze_bn(model)
    assert model.training is True
    assert model.detail.training is False and model.segment.training is False
    # requires_grad không bị re_freeze_bn đụng tới
    assert all(not p.requires_grad for p in model.detail.parameters())
    assert all(p.requires_grad for p in model.segment.parameters())


def test_trainable_param_counts_per_branch(tiny_model):
    counts = p5.trainable_param_counts(tiny_model)
    assert counts["detail"] == 0
    for name in ("segment", "bga", "head", "aux2", "aux3", "aux4", "aux5_4"):
        assert counts[name] > 0, name


def test_param_counts_total_trainable_frozen_consistent(tiny_model):
    total, trainable, frozen = p5.param_counts(tiny_model)
    assert total == trainable + frozen
    detail_total = sum(p.numel() for p in tiny_model.detail.parameters())
    assert frozen == detail_total
    assert trainable == total - detail_total


def test_build_param_groups_lrs_and_coverage(tiny_model):
    groups = p5.build_param_groups(tiny_model, lr_semantic=1e-5, lr_head=1e-4)
    assert len(groups) == 2
    by_name = {g["name"]: g for g in groups}
    assert by_name["semantic"]["lr"] == 1e-5
    assert by_name["bga_head_aux"]["lr"] == 1e-4
    n_semantic = sum(p.numel() for p in by_name["semantic"]["params"])
    n_head = sum(p.numel() for p in by_name["bga_head_aux"]["params"])
    n_segment = sum(p.numel() for p in tiny_model.segment.parameters())
    assert n_semantic == n_segment
    _, trainable, _ = p5.param_counts(tiny_model)
    assert n_semantic + n_head == trainable


def test_build_param_groups_rejects_if_detail_not_frozen():
    model = build_model(19, "train", 256)  # KHÔNG freeze -> detail vẫn requires_grad=True ở segment OK nhưng check assert semantic/head vẫn pass; test riêng cho segment bị đóng băng nhầm
    for p in model.segment.parameters():
        p.requires_grad_(False)
    with pytest.raises(AssertionError):
        p5.build_param_groups(model, 1e-5, 1e-4)


def _tiny_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 3, 64, 128, generator=g)
    y = torch.randint(0, 19, (1, 64, 128), generator=g)
    return x, y


def test_segment_grads_nonzero_detail_grads_none_after_backward():
    torch.manual_seed(1)
    model = build_model(19, "train", 256)
    p5.freeze_for_p5(model)
    x, y = _tiny_batch()
    outs = model(x)
    loss = ce_main_plus_aux(outs, y, 255, 1.0)
    loss.backward()
    assert all(p.grad is None for p in model.detail.parameters())
    segment_grads = [p.grad for p in model.segment.parameters()]
    assert all(g is not None for g in segment_grads)
    assert any(torch.any(g != 0) for g in segment_grads)


def test_segment_params_update_detail_params_and_bn_stats_unchanged_after_step():
    torch.manual_seed(2)
    model = build_model(19, "train", 256)
    p5.freeze_for_p5(model)
    opt = torch.optim.AdamW(p5.build_param_groups(model, lr_semantic=1e-2, lr_head=1e-2), weight_decay=0.0)

    detail_before = {n: p.detach().clone() for n, p in model.detail.named_parameters()}
    detail_bn_before = {n: m.running_mean.clone() for n, m in model.detail.named_modules()
                        if isinstance(m, torch.nn.BatchNorm2d)}
    segment_bn_before = {n: m.running_mean.clone() for n, m in model.segment.named_modules()
                         if isinstance(m, torch.nn.BatchNorm2d)}
    segment_weight_before = next(model.segment.parameters()).detach().clone()

    x, y = _tiny_batch(seed=3)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        outs = model(x)
        loss = ce_main_plus_aux(outs, y, 255, 1.0)
        loss.backward()
        opt.step()

    for n, before in detail_before.items():
        assert torch.equal(before, dict(model.detail.named_parameters())[n]), n
    for n, before in detail_bn_before.items():
        after = dict((nn, m) for nn, m in model.detail.named_modules()
                    if isinstance(m, torch.nn.BatchNorm2d))[n].running_mean
        assert torch.equal(before, after), n
    for n, before in segment_bn_before.items():
        after = dict((nn, m) for nn, m in model.segment.named_modules()
                    if isinstance(m, torch.nn.BatchNorm2d))[n].running_mean
        assert torch.equal(before, after), n  # BN running stats của segment vẫn đông cứng dù trainable

    segment_weight_after = next(model.segment.parameters()).detach().clone()
    assert not torch.equal(segment_weight_before, segment_weight_after)
