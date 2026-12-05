import torch

from src.engine.p1.losses import consistency_loss, uncertainty_weighted_consistency_loss


def test_uncertainty_weighted_zero_when_logits_equal():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 5, 5)
    w = torch.rand(2, 5, 5)
    loss = uncertainty_weighted_consistency_loss(logits, logits.clone(), w, kind="mse")
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)


def test_uncertainty_weighted_zero_weight_zeroes_region_contribution():
    torch.manual_seed(1)
    logits_a = torch.randn(1, 4, 4, 4)
    logits_b = torch.randn(1, 4, 4, 4)
    w_zero = torch.zeros(1, 4, 4)
    # weight toàn 0 -> loss = 0 (không ép consistency ở đâu cả), không chia 0 (có eps ở mẫu số)
    loss = uncertainty_weighted_consistency_loss(logits_a, logits_b, w_zero, kind="mse")
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)


def test_uncertainty_weighted_matches_plain_consistency_when_weight_is_one():
    torch.manual_seed(2)
    logits_a = torch.randn(2, 3, 6, 6)
    logits_b = torch.randn(2, 3, 6, 6)
    w_one = torch.ones(2, 6, 6)
    weighted = uncertainty_weighted_consistency_loss(logits_a, logits_b, w_one, kind="mse")
    plain = consistency_loss(logits_a, logits_b, kind="mse")
    assert torch.isclose(weighted, plain, atol=1e-6)


def test_uncertainty_weighted_default_weight_is_self_confidence_proxy():
    torch.manual_seed(3)
    logits_a = torch.randn(1, 4, 3, 3, requires_grad=True)
    logits_b = torch.randn(1, 4, 3, 3, requires_grad=True)
    loss = uncertainty_weighted_consistency_loss(logits_a, logits_b, weight_map=None, kind="mse")
    assert loss.requires_grad  # vẫn lan gradient qua logits (chỉ weight_map bị detach)
    loss.backward()
    assert logits_a.grad is not None and logits_b.grad is not None


def test_uncertainty_weighted_kl_zero_when_logits_equal():
    torch.manual_seed(4)
    logits = torch.randn(1, 5, 4, 4)
    w = torch.rand(1, 4, 4)
    loss = uncertainty_weighted_consistency_loss(logits, logits.clone(), w, kind="kl")
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-5)
