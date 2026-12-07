import pytest
import torch
import torch.nn.functional as F

from src.engine.p6.losses import (hyperbolic_distance_from_origin, hyperul_main,
                                   hyperul_main_plus_aux)


def test_hyperbolic_distance_is_twice_euclidean_norm():
    torch.manual_seed(0)
    logits = torch.randn(2, 19, 4, 4) * 5
    d = hyperbolic_distance_from_origin(logits)
    expected = 2.0 * logits.norm(dim=1)
    assert torch.allclose(d, expected)


def test_hyperul_main_rejects_bad_hyperparams():
    logits = torch.randn(1, 3, 2, 2)
    y = torch.zeros(1, 2, 2, dtype=torch.long)
    with pytest.raises(ValueError):
        hyperul_main(logits, y, 255, t=0.0, h_r=1.0)
    with pytest.raises(ValueError):
        hyperul_main(logits, y, 255, t=1.0, h_r=0.0)
    with pytest.raises(ValueError):
        hyperul_main(logits, y, 255, t=1.0, h_r=1.5)


def test_hyperul_main_raises_when_all_pixels_ignored():
    logits = torch.randn(1, 3, 2, 2)
    y = torch.full((1, 2, 2), 255, dtype=torch.long)
    with pytest.raises(ValueError):
        hyperul_main(logits, y, 255, t=2.718281828, h_r=1.0)


def _manual_hyperul(logits, y, ignore_label, t, h_r, eps=1e-8):
    """Tính tay (vòng lặp pixel) để đối chiếu với hyperul_main, độc lập cách viết vector hoá."""
    n = logits.shape[0]
    ce = F.cross_entropy(logits, y, ignore_index=ignore_label, reduction="none")
    total_loss, total_keep = 0.0, 0
    for i in range(n):
        valid_idx = (y[i] != ignore_label).nonzero(as_tuple=False)
        if valid_idx.numel() == 0:
            continue
        dists = {}
        for (h, w) in valid_idx.tolist():
            dists[(h, w)] = 2.0 * logits[i, :, h, w].norm().item()
        d_max = max(dists.values())
        d_min = min(dists.values())
        thresh = d_min + h_r * (d_max - d_min)
        for (h, w), dval in dists.items():
            uw = 1.0 / torch.log(torch.tensor(t + dval / (d_max + eps))).item()
            if dval <= thresh:
                total_loss += ce[i, h, w].item() * uw
                total_keep += 1
    return total_loss / total_keep


def test_hyperul_main_matches_manual_reference_h_r_1():
    torch.manual_seed(1)
    logits = torch.randn(2, 5, 3, 3) * 3
    y = torch.randint(0, 5, (2, 3, 3))
    out = hyperul_main(logits, y, 255, t=2.718281828, h_r=1.0).item()
    ref = _manual_hyperul(logits, y, 255, t=2.718281828, h_r=1.0)
    assert out == pytest.approx(ref, rel=1e-4)


def test_hyperul_main_matches_manual_reference_h_r_partial_and_ignore_label():
    torch.manual_seed(2)
    logits = torch.randn(2, 5, 4, 4) * 4
    y = torch.randint(0, 5, (2, 4, 4))
    y[0, 0, 0] = 255
    y[1, 1, 2] = 255
    out = hyperul_main(logits, y, 255, t=1.5, h_r=0.5).item()
    ref = _manual_hyperul(logits, y, 255, t=1.5, h_r=0.5)
    assert out == pytest.approx(ref, rel=1e-4)


def test_h_r_one_keeps_every_valid_pixel_h_r_half_drops_some():
    torch.manual_seed(3)
    logits = torch.randn(1, 5, 8, 8) * 6  # đa dạng norm -> d_min/d_max cách xa nhau
    y = torch.randint(0, 5, (1, 8, 8))

    def n_kept(h_r):
        d = hyperbolic_distance_from_origin(logits)[0]
        valid = y[0] != 255
        d_valid = d[valid]
        d_max, d_min = d_valid.max(), d_valid.min()
        thresh = d_min + h_r * (d_max - d_min)
        return int((valid & (d <= thresh)).sum())

    assert n_kept(1.0) == int((y[0] != 255).sum())
    assert n_kept(0.3) < n_kept(1.0)


def test_hyperul_main_plus_aux_isolates_main_from_aux():
    torch.manual_seed(4)
    main = torch.randn(1, 5, 3, 3, requires_grad=True)
    aux1 = torch.randn(1, 5, 3, 3, requires_grad=True)
    aux2 = torch.randn(1, 5, 3, 3, requires_grad=True)
    y = torch.randint(0, 5, (1, 3, 3))
    outs = (main, aux1, aux2)
    loss = hyperul_main_plus_aux(outs, y, 255, aux_weight=0.5, t=2.0, h_r=1.0)
    expected = (hyperul_main(main, y, 255, t=2.0, h_r=1.0)
                + 0.5 * F.cross_entropy(aux1, y, ignore_index=255)
                + 0.5 * F.cross_entropy(aux2, y, ignore_index=255))
    assert torch.allclose(loss, expected)
    loss.backward()
    assert main.grad is not None and aux1.grad is not None and aux2.grad is not None


def test_hyperul_main_gradient_flows_to_logits():
    torch.manual_seed(5)
    logits = torch.randn(1, 4, 3, 3, requires_grad=True)
    y = torch.randint(0, 4, (1, 3, 3))
    loss = hyperul_main(logits, y, 255, t=2.718281828, h_r=1.0)
    loss.backward()
    assert logits.grad is not None and torch.any(logits.grad != 0)
