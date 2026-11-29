import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.data.acdc_dataset import ACDCDataset, TestSetAccessError
from src.data.acdc_listing import gt_path_for
from src.data.acdc_unlabeled import ACDCUnlabeled
from src.engine import adabn as A
from src.engine.config import load_config
from src.models.build import build_model

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "base.yaml")
sys.path.insert(0, str(ROOT / "scripts"))


class TinyNet(nn.Module):
    """conv -> BN -> ReLU -> conv -> BN (2 BN); BN thứ hai phụ thuộc thống kê BN thứ nhất."""

    def __init__(self):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(3, 6, 3, padding=1), nn.BatchNorm2d(6)
        self.c2, self.b2 = nn.Conv2d(6, 4, 3, padding=1), nn.BatchNorm2d(4)
        self.drop = nn.Dropout(0.5)

    def forward(self, x):
        return self.b2(self.c2(self.drop(torch.relu(self.b1(self.c1(x))))))


def _data(n_batches=6, bs=2, seed=0, shift=3.0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(bs, 3, 8, 8, generator=g) * (1 + 0.5 * k) + shift * k for k in range(n_batches)]


def _net(seed=1):
    torch.manual_seed(seed)
    net = TinyNet()
    for m in (net.b1, net.b2):
        m.running_mean.uniform_(-1, 1)
        m.running_var.uniform_(0.5, 2)
    return net.eval()


ident = lambda x: x  # noqa: E731


# (S5) gộp chính xác = phép tính trực tiếp float64 trên toàn bộ dữ liệu, tại điểm bất động
def test_pooled_matches_direct_float64_at_fixed_point():
    data = _data()
    net = _net()
    passes, conv = A.adapt_pooled(net, lambda: iter(data), ident, max_passes=60, tol=1e-6)  # float32 lưu trữ: không đòi tol < 1e-6
    assert conv and len(passes) >= 2
    ref = _net()
    A.load_bn_stats(ref, A.extract_bn_stats(net))
    ref = ref.double().eval()
    X = torch.cat(data).double()
    with torch.no_grad():
        h1 = ref.c1(X)
        i1 = h1.permute(0, 2, 3, 1).reshape(-1, 6).numpy()
        o1 = ref.drop(torch.relu(ref.b1(h1)))
        i2 = ref.c2(o1).permute(0, 2, 3, 1).reshape(-1, 4).numpy()
    for bn, arr in ((net.b1, i1), (net.b2, i2)):
        np.testing.assert_allclose(bn.running_mean.double().numpy(), arr.mean(0), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(bn.running_var.double().numpy(), arr.var(0, ddof=1), rtol=1e-4)  # không chệch (n-1)


def test_pooled_exact_first_layer_single_pass():
    data = _data()
    net = _net()
    A.adapt_pooled(net, lambda: iter(data), ident, max_passes=1, tol=0.0)
    with torch.no_grad():
        h = net.c1(torch.cat(data).double() if False else torch.cat(data)).double()
    arr = h.permute(0, 2, 3, 1).reshape(-1, 6).numpy()
    np.testing.assert_allclose(net.b1.running_mean.double().numpy(), arr.mean(0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(net.b1.running_var.double().numpy(), arr.var(0, ddof=1), rtol=1e-5)
    assert int(net.b1.num_batches_tracked) == len(data)


def test_momentum_none_gives_smaller_variance_than_pooled():
    data = _data()
    n1, n2 = _net(), _net()
    for n in (n1, n2):
        n.c1.weight.data.abs_()  # mọi kênh nhận độ lệch giữa các batch (shift * tổng trọng số > 0)
    A.adapt_pooled(n1, lambda: iter(data), ident, max_passes=1, tol=0.0)  # lượt 1: lớp đầu độc lập thống kê
    A.adapt_momentum(n2, iter(data), ident)
    assert (n2.b1.running_var < n1.b1.running_var).all()  # trung bình phương sai batch < phương sai gộp
    # trung bình (mean) giống nhau vì các batch bằng cỡ nhau
    torch.testing.assert_close(n1.b1.running_mean, n2.b1.running_mean, rtol=1e-4, atol=1e-5)
    assert n2.b1.momentum == 0.1 and not n2.b1.training and int(n2.b1.num_batches_tracked) == len(data)


def test_convergence_stops_early_and_reports_not_converged():
    data = _data()
    p_, conv = A.adapt_pooled(_net(), lambda: iter(data), ident, max_passes=60, tol=1e-6)
    assert conv and len(p_) < 60
    passes, conv = A.adapt_pooled(_net(), lambda: iter(data), ident, max_passes=1, tol=0.0)
    assert not conv and len(passes) == 1


def test_adapt_leaves_weights_untouched_and_params_not_trained():
    data = _data()
    net = _net()
    before = {k: v.clone() for k, v in net.state_dict().items() if "running" not in k and "num_batches" not in k}
    A.adapt_pooled(net, lambda: iter(data), ident, max_passes=2, tol=0.0)
    for k, v in before.items():
        assert torch.equal(v, net.state_dict()[k]), k
    assert not net.training


def test_set_adapt_mode_momentum_only_bn_train_during_pass():
    seen = {}

    class Spy(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = TinyNet().eval()

        def forward(self, x):
            seen["bn"] = [m.training for m in (self.net.b1, self.net.b2)]
            seen["drop"] = self.net.drop.training
            seen["mom"] = [m.momentum for m in (self.net.b1, self.net.b2)]
            seen["stats0"] = [int(m.num_batches_tracked) for m in (self.net.b1, self.net.b2)]
            return self.net(x)

    sp = Spy()
    A.adapt_momentum(sp, iter(_data(2)), ident, names=["net.b1", "net.b2"])
    assert seen["bn"] == [True, True] and seen["drop"] is False and seen["mom"] == [None, None]
    assert seen["stats0"] == [1, 1]  # lượt thứ hai (đã reset ở đầu, tích luỹ 1 batch trước batch cuối)


# BN aux không bị đụng, 54 BN được cập nhật, trên mạng BiSeNetV2 thật (trọng số ngẫu nhiên, CPU, ảnh nhỏ)
def test_bisenet_forward_bn_set_and_aux_untouched():
    net = build_model(19, "train", 256)
    net.aux_mode = "eval"
    net.eval()
    names = A.forward_bn_names(net)
    assert len(A.bn_modules(net)) == 62 and len(names) == 54
    before = A.extract_bn_stats(net)
    g = torch.Generator().manual_seed(0)
    data = [torch.randn(2, 3, 64, 128, generator=g) + k for k in range(2)]
    passes, _ = A.adapt_pooled(net, lambda: iter(data), ident, max_passes=1, tol=0.0)
    after = A.extract_bn_stats(net)
    unchanged = A.unchanged_modules(after, before)
    aux = [n for n in A.bn_modules(net) if n not in names]
    assert len(aux) == 8 and set(unchanged) == set(aux)
    assert passes[0]["n_bn_updated"] == 54 and not net.training
    assert all(int(after[n]["num_batches_tracked"]) == 2 for n in names)
    assert all(torch.equal(after[n]["num_batches_tracked"], before[n]["num_batches_tracked"]) for n in aux)


# (S2) nạp lại chính thống kê qua load_bn_stats cho logits y hệt; save/load; từ chối ghi đè
def test_s2_reload_own_stats_identical_logits_and_save_roundtrip(tmp_path):
    net = build_model(19, "train", 256)
    net.aux_mode = "eval"
    net.eval()
    for m in A.bn_modules(net).values():
        m.running_mean.normal_()
        m.running_var.uniform_(0.5, 2)
    x = torch.randn(1, 3, 64, 128)
    with torch.no_grad():
        ref = net(x)[0]
    stats = A.extract_bn_stats(net)
    other = build_model(19, "train", 256)
    other.aux_mode = "eval"
    other.eval()
    other.load_state_dict(net.state_dict())
    for m in A.bn_modules(other).values():
        m.running_mean.zero_()
        m.running_var.fill_(1.0)
    with torch.no_grad():
        assert not torch.equal(other(x)[0], ref)
    p = tmp_path / "d" / "bn_stats.pt"
    sha = A.save_bn_stats(stats, p, {"k": "v"})
    assert sha == A.sha256_file(p) and not list(p.parent.glob("*.tmp"))
    with pytest.raises(FileExistsError):
        A.save_bn_stats(stats, p)
    A.load_bn_stats(other, p)  # đường dẫn, weights_only=True
    with torch.no_grad():
        assert torch.equal(other(x)[0], ref)
    A.load_bn_stats(other, stats)
    assert A.stats_equal(A.extract_bn_stats(other), stats)


def test_load_bn_stats_strict(tmp_path):
    net = _net()
    st = A.extract_bn_stats(net)
    del st["b2"]
    with pytest.raises(RuntimeError, match="không khớp"):
        A.load_bn_stats(net, st)
    st = A.extract_bn_stats(net)
    st["b1"]["running_mean"] = torch.zeros(5)
    with pytest.raises(RuntimeError, match="shape"):
        A.load_bn_stats(net, st)


# (S3) tất định: hai lần cho cùng kết quả; hàm so sánh
def test_s3_determinism_helpers():
    data = _data()
    a, b = _net(), _net()
    A.adapt_pooled(a, lambda: iter(data), ident, max_passes=3, tol=0.0)
    A.adapt_pooled(b, lambda: iter(data), ident, max_passes=3, tol=0.0)
    sa, sb = A.extract_bn_stats(a), A.extract_bn_stats(b)
    assert A.stats_equal(sa, sb) and A.max_abs_rel_diff(sa, sb) == 0.0
    sb["b1"]["running_var"] = sb["b1"]["running_var"] * (1 + 1e-5)
    assert not A.stats_equal(sa, sb) and A.max_abs_rel_diff(sa, sb) == pytest.approx(1e-5, rel=1e-2)


# dataset không nhãn
def _tree(tmp_path, with_gt):
    rel = "rgb_anon/fog/train/GOPR0001/GOPR0001_frame_000001_rgb_anon.png"
    (tmp_path / rel).parent.mkdir(parents=True)
    cv2.imwrite(str(tmp_path / rel), np.random.RandomState(0).randint(0, 255, (64, 96, 3), np.uint8))
    if with_gt:
        g = tmp_path / gt_path_for(rel)
        g.parent.mkdir(parents=True)
        cv2.imwrite(str(g), np.zeros((64, 96), np.uint8))
    lst = tmp_path / "l.txt"
    lst.write_text(rel + "\n", encoding="utf-8")
    return lst


def test_unlabeled_reads_no_gt_and_equals_eval_image(tmp_path):
    lst = _tree(tmp_path, with_gt=False)  # KHÔNG có thư mục gt/
    x = ACDCUnlabeled(tmp_path, lst, CFG["data"])[0]
    assert x.shape == (3, 64, 96) and x.dtype == torch.float32
    t2 = tmp_path / "w"
    t2.mkdir()
    lst2 = _tree(t2, with_gt=True)
    y, _ = ACDCDataset(t2, lst2, CFG["data"], "eval")[0]
    assert torch.equal(x, y)


def test_unlabeled_guard_and_order(tmp_path):
    bad = tmp_path / "b.txt"
    bad.write_text("rgb_anon/fog/val/S/a_rgb_anon.png\n", encoding="utf-8")
    with pytest.raises(TestSetAccessError):
        ACDCUnlabeled(tmp_path, bad, CFG["data"])
    with pytest.raises(TestSetAccessError):
        ACDCUnlabeled(ROOT, ROOT / "splits" / "acdc_test_clean.txt", CFG["data"])
    ds = ACDCUnlabeled(ROOT / "nonexistent", ROOT / "splits" / "acdc_train.txt", CFG["data"])
    lines = [l.strip() for l in (ROOT / "splits" / "acdc_train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert ds.rgb_paths == lines and len(ds) == 1198 and len(ds) % 2 == 0


# (S4)
def test_s4_train_valid_disjoint_and_config():
    tr = set((ROOT / "splits" / "acdc_train.txt").read_text(encoding="utf-8").split())
    va = set((ROOT / "splits" / "acdc_valid.txt").read_text(encoding="utf-8").split())
    assert not tr & va
    assert not any({"val", "test"} & set(p.split("/")) for p in tr)
    ac = load_config(ROOT / "configs" / "adapt_bn.yaml")
    assert ac["list"] == "splits/acdc_train.txt" and ac["expected_n_images"] == 1198 and ac["batch_size"] == 2
    assert ac["method"] == "momentum" and "pooled" not in ac
    assert ac["momentum"]["out_dir"] == "runs/bn_stats/b1_adabn_momentum"
    assert ac["pooled1"]["out_dir"] == "runs/bn_stats/b1_adabn_pooled1"
    e1 = load_config(ROOT / "configs" / "eval_b1_adabn_acdc_valid.yaml")
    e2 = load_config(ROOT / "configs" / "eval_b1s_adabn_pooled1_acdc_valid.yaml")
    assert e1["model"]["bn_stats"] == ac["momentum"]["out_dir"] + "/bn_stats.pt"
    assert e2["model"]["bn_stats"] == ac["pooled1"]["out_dir"] + "/bn_stats.pt"
    assert e1["list"] == e2["list"] == "splits/acdc_valid.txt"
    assert not (ROOT / "configs" / "eval_b1m_adabn_acdc_valid.yaml").exists()


def test_adapt_script_offers_only_momentum_method():
    src = (ROOT / "scripts" / "adapt_bn.py").read_text(encoding="utf-8")
    assert 'choices=["momentum", "exact"]' in src and "adapt_pooled" not in src and "adapt_momentum_pooled1" in src
    doc = (ROOT / "src" / "engine" / "adabn.py").read_text(encoding="utf-8")
    assert "không hội tụ" in doc and "không dùng" in doc


# ---- đường momentum + pooled1 trong CÙNG một lượt ----
def test_pooled1_hook_does_not_change_momentum_stats_bitwise():
    data = _data()
    n1, n2 = _net(), _net()
    A.adapt_momentum(n1, iter(data), ident)
    _, mom, _ = A.adapt_momentum_pooled1(n2, iter(data), ident)
    assert A.stats_equal(mom, A.extract_bn_stats(n1))
    assert A.stats_equal(A.extract_bn_stats(n2), A.extract_bn_stats(n1))  # kể cả buffer thật của mô hình
    assert not n2.training and n2.b1.momentum == 0.1


def test_pooled1_matches_direct_float64_with_bn_in_train_mode():
    data = _data()
    net = _net()
    _, mom, pooled = A.adapt_momentum_pooled1(net, iter(data), ident)
    ref = _net().double().eval()  # Dropout eval, BN train (batch stats ở các lớp trước), như lượt thích nghi
    ref.b1.train()
    ref.b2.train()
    cap = {"b1": [], "b2": []}
    for k in ("b1", "b2"):
        getattr(ref, k).register_forward_pre_hook(lambda m, a, k=k: cap[k].append(a[0].detach().clone()))
    with torch.no_grad():
        for x in data:
            ref(x.double())
    for k in ("b1", "b2"):
        arr = torch.cat([t.permute(0, 2, 3, 1).reshape(-1, t.shape[1]) for t in cap[k]]).numpy()
        np.testing.assert_allclose(pooled[k]["running_mean"].double().numpy(), arr.mean(0), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(pooled[k]["running_var"].double().numpy(), arr.var(0, ddof=1), rtol=1e-4)  # n-1
        assert int(pooled[k]["num_batches_tracked"]) == len(data)
    # khi các batch có trung bình khác nhau, phương sai momentum nhỏ hơn phương sai gộp (lớp đầu)
    assert (mom["b1"]["running_var"] <= pooled["b1"]["running_var"] * 1.01).all()


def test_pooled1_on_real_net_aux_equal_checkpoint_and_54_updated():
    net = build_model(19, "train", 256)
    net.aux_mode = "eval"
    net.eval()
    before = A.extract_bn_stats(net)
    g = torch.Generator().manual_seed(0)
    data = [torch.randn(2, 3, 64, 128, generator=g) + k for k in range(2)]
    _, mom, pooled = A.adapt_momentum_pooled1(net, iter(data), ident)
    names = A.forward_bn_names(net)
    aux = [n for n in before if n not in names]
    assert len(names) == 54 and len(aux) == 8
    for st in (mom, pooled):
        assert set(A.unchanged_modules(st, before)) == set(aux) and len(st) == 62
        assert all(torch.equal(st[n]["num_batches_tracked"], before[n]["num_batches_tracked"]) for n in aux)
        assert all(int(st[n]["num_batches_tracked"]) == 2 for n in names)


def test_compare_groups_s6():
    def st(v, m):
        return {n: {"running_var": torch.full((4,), v), "running_mean": torch.full((4,), m), "num_batches_tracked": torch.tensor(1)}
                for n in ("detail.a", "segment.b", "bga.c", "head.d", "aux2.x")}
    eps = {n: 1e-5 for n in st(1, 0)}
    r = A.compare_groups(st(2.0, 1.0), st(1.0, 0.0), eps)
    assert set(r) == {"detail", "segment", "bga", "head"}  # aux không tính
    for g in r.values():
        assert g["n_channels"] == 4
        assert g["var_rel_median"] == pytest.approx(1.0 / (2.0 + 1e-5), rel=1e-5) == pytest.approx(g["var_rel_max"], rel=1e-5)
        assert g["mean_rel_median"] == pytest.approx(1.0 / (2.0 + 1e-5) ** 0.5, rel=1e-5)


def test_s3_determinism_momentum_and_pooled1():
    data = _data()
    a, b = _net(), _net()
    _, ma, pa = A.adapt_momentum_pooled1(a, iter(data), ident)
    _, mb, pb = A.adapt_momentum_pooled1(b, iter(data), ident)
    assert A.stats_equal(ma, mb) and A.stats_equal(pa, pb)
    assert A.max_abs_rel_diff(ma, mb) == 0.0 and A.max_abs_rel_diff(pa, pb) == 0.0


# eval_model: nạp bn_stats; không có khoá thì giữ nguyên (B0)
def test_eval_model_bn_stats_hook(tmp_path):
    import eval_model as em
    net = _net()
    st0 = A.extract_bn_stats(net)

    class L:
        lines = []

        def log(self, m):
            self.lines.append(m)
    lg = L()
    assert em.maybe_load_bn_stats(net, {"name": "x"}, lg) == (None, None)
    assert em.maybe_load_bn_stats(net, {"model": None}, lg) == (None, None)
    assert A.stats_equal(A.extract_bn_stats(net), st0)
    other = _net(seed=7)
    for m in A.bn_modules(other).values():
        m.running_mean.fill_(5.0)
    p = tmp_path / "bn.pt"
    sha = A.save_bn_stats(other, p)
    em.ROOT = tmp_path  # đường dẫn tương đối so với ROOT
    rel, sha2 = em.maybe_load_bn_stats(net, {"model": {"bn_stats": "bn.pt"}}, lg)
    assert rel == "bn.pt" and sha2 == sha and torch.equal(net.b1.running_mean, torch.full((6,), 5.0))
    assert any("bn_stats=bn.pt" in l for l in lg.lines)
