"""Kiểm B1-exact (AdaBN gộp chính xác theo từng tầng) trên mạng nhỏ và dữ liệu giả."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.engine import adabn as A
from src.engine.config import load_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def ident(x):
    return x


class BranchNet(nn.Module):
    """Chuỗi BN có nhánh song song, BN ở đầu phụ (aux2, không được gọi) và BN trên đầu vào 1x1 (như CEBlock).

    thứ tự thực thi: b0 -> [nhánh A: bA] -> [nhánh B: bB1, bB2] -> b3 -> b4 -> bg (đầu vào đã lấy trung bình HW)."""

    def __init__(self):
        super().__init__()
        self.c0, self.b0 = nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4)
        self.cA, self.bA = nn.Conv2d(4, 4, 3, padding=1), nn.BatchNorm2d(4)
        self.cB1, self.bB1 = nn.Conv2d(4, 4, 3, padding=1), nn.BatchNorm2d(4)
        self.cB2, self.bB2 = nn.Conv2d(4, 4, 3, padding=1), nn.BatchNorm2d(4)
        self.c3, self.b3 = nn.Conv2d(4, 5, 3, padding=1), nn.BatchNorm2d(5)
        self.c4, self.b4 = nn.Conv2d(5, 5, 3, padding=1), nn.BatchNorm2d(5)
        self.bg = nn.BatchNorm2d(5)
        self.aux2 = nn.Sequential(nn.Conv2d(5, 3, 1), nn.BatchNorm2d(3))  # không được gọi trong forward
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):  # tham số affine và thống kê checkpoint không tầm thường
                nn.init.uniform_(m.weight, 0.5, 1.5)
                nn.init.uniform_(m.bias, -0.5, 0.5)
                m.running_mean.uniform_(-1, 1)
                m.running_var.uniform_(0.5, 2)

    def forward(self, x):
        h = torch.relu(self.b0(self.c0(x)))
        a = self.bA(self.cA(h))
        b = self.bB2(self.cB2(torch.relu(self.bB1(self.cB1(h)))))
        h = torch.relu(a + b)
        h = torch.relu(self.b3(self.c3(h)))
        h = self.b4(self.c4(h))
        return self.bg(h.mean(dim=(2, 3), keepdim=True))


EXPECTED_ORDER = ["b0", "bA", "bB1", "bB2", "b3", "b4", "bg"]


def _net(seed=0):
    torch.manual_seed(seed)
    return BranchNet().eval()


def _data(n_batches=5, bs=2, seed=0, shift=3.0):
    """Mỗi batch lệch mean và độ lớn khác nhau, nên phương sai gộp khác trung bình phương sai từng batch."""
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(bs, 3, 8, 8, generator=g) * (1 + 0.5 * k) + shift * k for k in range(n_batches)]


def _snapshot(net):
    return ({k: v.detach().clone() for k, v in net.state_dict().items()}, {n: m.training for n, m in net.named_modules()})


def _same(s1, s2):
    return s1[1] == s2[1] and s1[0].keys() == s2[0].keys() and all(torch.equal(s1[0][k], s2[0][k]) for k in s1[0])


# (1) thuật toán từng tầng khớp phép tính độc lập bằng numpy float64
def test_exact_matches_independent_float64_reference():
    net, data = _net(), _data()
    info, stats, n_samples, order = A.adapt_exact(net, lambda: iter(data), ident)
    assert order == EXPECTED_ORDER and info["n_batches"] == len(data) and info["n_bn_updated"] == 7

    sd = {k: v.detach().double().numpy() for k, v in net.state_dict().items() if not k.endswith("num_batches_tracked")}
    x = torch.cat(data).double().numpy()

    def conv(a, name):
        return F.conv2d(torch.from_numpy(a), torch.from_numpy(sd[f"{name}.weight"]), torch.from_numpy(sd[f"{name}.bias"]),
                        padding=1).numpy()

    def bn_ref(a, name):
        """thống kê gộp của a (n-1, trên mọi mẫu và điểm ảnh), rồi chuẩn hoá bằng chính thống kê đó."""
        mean = a.mean(axis=(0, 2, 3))
        var = a.var(axis=(0, 2, 3), ddof=1)
        got_m, got_v = stats[name]["running_mean"].double().numpy(), stats[name]["running_var"].double().numpy()
        np.testing.assert_allclose(got_m, mean, rtol=2e-4, atol=2e-5, err_msg=name)
        np.testing.assert_allclose(got_v, var, rtol=2e-4, atol=2e-5, err_msg=name)
        w, b = sd[f"{name}.weight"], sd[f"{name}.bias"]
        sh = (1, -1, 1, 1)
        return (a - mean.reshape(sh)) / np.sqrt(var.reshape(sh) + 1e-5) * w.reshape(sh) + b.reshape(sh)

    relu = lambda a: np.maximum(a, 0)  # noqa: E731
    h = relu(bn_ref(conv(x, "c0"), "b0"))
    a_ = bn_ref(conv(h, "cA"), "bA")
    b_ = bn_ref(conv(relu(bn_ref(conv(h, "cB1"), "bB1")), "cB2"), "bB2")
    h = relu(a_ + b_)
    h = relu(bn_ref(conv(h, "c3"), "b3"))
    h = bn_ref(conv(h, "c4"), "b4")
    bn_ref(h.mean(axis=(2, 3), keepdims=True), "bg")
    # BN của đầu phụ giữ nguyên checkpoint
    ref = _net()
    assert torch.equal(stats["aux2.1"]["running_mean"], ref.aux2[1].running_mean)
    assert torch.equal(stats["aux2.1"]["running_var"], ref.aux2[1].running_var)


# (2) mỗi BN chạy đúng một lần mỗi forward; thứ tự giống nhau giữa các forward
def test_each_bn_runs_once_and_order_is_stable():
    net = _net()
    order = A.execution_order(net, [torch.zeros(1, 3, 8, 8), torch.zeros(2, 3, 12, 16)])
    assert order == EXPECTED_ORDER and "aux2.1" not in order and len(order) == 7


def test_bn_called_twice_is_rejected():
    class Twice(nn.Module):
        def __init__(self):
            super().__init__()
            self.c, self.bn = nn.Conv2d(3, 3, 1), nn.BatchNorm2d(3)

        def forward(self, x):
            return self.bn(self.bn(self.c(x)))

    with pytest.raises(RuntimeError, match="nhiều hơn một lần"):
        A.execution_order(Twice().eval(), [torch.zeros(1, 3, 4, 4)])


def test_order_differing_between_forwards_is_rejected():
    class Flip(nn.Module):
        def __init__(self):
            super().__init__()
            self.b1, self.b2 = nn.BatchNorm2d(3), nn.BatchNorm2d(3)

        def forward(self, x):
            return self.b2(self.b1(x)) if x.shape[-1] == 4 else self.b1(self.b2(x))

    with pytest.raises(RuntimeError, match="thứ tự"):
        A.execution_order(Flip().eval(), [torch.zeros(1, 3, 4, 4), torch.zeros(1, 3, 8, 8)])


# (3) thoát sớm không để lại tác dụng phụ và không đổi kết quả của các lượt khác
def test_early_exit_has_no_side_effects():
    net, data = _net(), _data()
    x = torch.randn(2, 3, 8, 8)
    before, out_before = _snapshot(net), net(x).detach().clone()
    hook_calls = []
    user_handle = net.b3.register_forward_pre_hook(lambda m, a: hook_calls.append(1))
    n_hooks = {n: len(m._forward_pre_hooks) for n, m in net.named_modules()}

    mean, var, n, calls = A.collect_bn_input_stats(net, "b3", iter(data), ident)
    assert calls == len(data) and len(hook_calls) == len(data)  # hook người dùng vẫn chạy, đúng một lần mỗi batch
    assert {n_: len(m._forward_pre_hooks) for n_, m in net.named_modules()} == n_hooks  # chỉ hook của hàm đã được gỡ
    assert _same(before, _snapshot(net))  # buffer, tham số, chế độ train/eval không đổi
    assert torch.equal(net(x), out_before) and torch.is_grad_enabled()
    user_handle.remove()

    # kết quả của BN khác không đổi (bằng từng bit) dù đã chạy thoát sớm ở BN b3 trước đó
    m_after = A.collect_bn_input_stats(net, "b4", iter(data), ident)
    fresh = A.collect_bn_input_stats(_net(), "b4", iter(data), ident)
    assert all(torch.equal(p, q) for p, q in zip(m_after[:2], fresh[:2])) and m_after[2] == fresh[2]


def test_early_exit_does_not_run_later_layers():
    net = _net()
    called = []
    net.b4.register_forward_pre_hook(lambda m, a: called.append("b4"))
    net.bg.register_forward_pre_hook(lambda m, a: called.append("bg"))
    A.collect_bn_input_stats(net, "b3", iter(_data(2)), ident)
    assert called == []  # các BN sau không chạy
    A.collect_bn_input_stats(net, "b4", iter(_data(2)), ident)
    assert called == ["b4", "b4"]


def test_early_exit_hook_removed_when_forward_raises_other_error():
    net = _net()
    n_hooks = {n: len(m._forward_pre_hooks) for n, m in net.named_modules()}
    with pytest.raises(RuntimeError):
        A.collect_bn_input_stats(net, "b3", iter([torch.zeros(1, 7, 8, 8)]), ident)  # sai số kênh vào c0
    assert {n: len(m._forward_pre_hooks) for n, m in net.named_modules()} == n_hooks


# (4) S7 trên mạng giả: thống kê gộp lại ≈ thống kê đã lưu
def test_s7_verification_near_zero_and_detects_wrong_order():
    net, data = _net(), _data()
    A.adapt_exact(net, lambda: iter(data), ident)
    s7 = A.verify_exact(net, lambda: iter(data), ident)
    assert s7["max_rel"] < 1e-5 and set(s7["per_bn"]) == set(EXPECTED_ORDER)
    # thống kê tính sai thứ tự (tất cả BN lấy từ checkpoint thay vì từng tầng) bị S7 phát hiện
    wrong = _net()
    wrong_stats = A.extract_bn_stats(net)
    ref = A.extract_bn_stats(_net())
    for n in ("b3", "b4"):
        wrong_stats[n] = ref[n]
    A.load_bn_stats(wrong, wrong_stats)
    assert A.verify_exact(wrong, lambda: iter(data), ident)["max_rel"] > 1e-2


# (5) exact khác momentum khi mean lệch giữa các batch
def test_exact_differs_from_momentum_when_batch_means_differ():
    data = _data(shift=15.0)
    n_exact, n_mom = _net(), _net()
    _, st_exact, _, _ = A.adapt_exact(n_exact, lambda: iter(data), ident)
    A.adapt_momentum(n_mom, iter(data), ident)
    ve, vm = st_exact["b0"]["running_var"].double(), A.extract_bn_stats(n_mom)["b0"]["running_var"].double()
    assert float(ve.mean()) > 1.1 * float(vm.mean())  # phương sai gộp lớn hơn trung bình phương sai từng batch
    # khi mọi batch giống nhau (cùng mean) thì BN đầu tiên hai cách xấp xỉ bằng nhau (chỉ khác hệ số n/(n-1))
    same = [torch.randn(4, 3, 8, 8, generator=torch.Generator().manual_seed(1))] * 4
    n1, n2 = _net(), _net()
    _, st1, _, _ = A.adapt_exact(n1, lambda: iter(same), ident)
    A.adapt_momentum(n2, iter(same), ident)
    np.testing.assert_allclose(st1["b0"]["running_mean"].numpy(), A.extract_bn_stats(n2)["b0"]["running_mean"].numpy(), rtol=1e-5, atol=1e-6)


# (6) hook đếm đúng số phần tử mỗi kênh
def test_sample_counts_per_bn():
    data = _data(n_batches=5, bs=2)  # 10 ảnh 8x8
    _, _, n_samples, _ = A.adapt_exact(_net(), lambda: iter(data), ident)
    assert {k: v for k, v in n_samples.items() if k != "bg"} == {k: 10 * 8 * 8 for k in EXPECTED_ORDER if k != "bg"}
    assert n_samples["bg"] == 10  # BN trên đầu vào 1x1: mỗi ảnh một mẫu


def test_collect_returns_sample_count_and_calls():
    data = _data(n_batches=3, bs=2)
    mean, var, n, calls = A.collect_bn_input_stats(_net(), "b0", iter(data), ident)
    assert n == 6 * 8 * 8 and calls == 3 and mean.dtype == torch.float64 and var.dtype == torch.float64


def test_adapt_exact_is_deterministic_and_sets_num_batches_tracked():
    data = _data()
    n1, n2 = _net(), _net()
    _, s1, _, _ = A.adapt_exact(n1, lambda: iter(data), ident)
    _, s2, _, _ = A.adapt_exact(n2, lambda: iter(data), ident)
    assert A.stats_equal(s1, s2)
    assert all(int(s1[n]["num_batches_tracked"]) == len(data) for n in EXPECTED_ORDER)
    assert not n1.training and all(not m.training for m in n1.modules())


# --- cấu hình và script ---
def test_exact_configs():
    ac = load_config(ROOT / "configs" / "adapt_bn_exact.yaml")
    assert ac["method"] == "exact" and ac["subset_stride"] == 4 and ac["expected_n_images"] == 300
    assert ac["batch_size"] == 2 and ac["determinism_check"]["n_images"] == 20 and ac["determinism_check"]["rel_tol"] == 1e-6
    assert ac["s7"]["rel_tol"] == 1e-5 and ac["exact"]["out_dir"] == "runs/bn_stats/b1_adabn_exact"
    assert ac["expected_forward_bn"] == 54 and ac["expected_total_bn"] == 62
    ec = load_config(ROOT / "configs" / "eval_b1x_adabn_exact_acdc_valid.yaml")
    assert ec["model"]["bn_stats"] == "runs/bn_stats/b1_adabn_exact/bn_stats.pt"
    assert ec["dataset"] == "acdc_valid" and ec["list"] == "splits/acdc_valid.txt" and ec["batch_size"] == 1
    assert ec["expected_n_images"] == 402 and ec["expected_per_condition"] == {"fog": 81, "night": 93, "rain": 154, "snow": 74}


def test_exact_subset_is_every_fourth_line_and_disjoint_from_valid():
    full = [l.strip() for l in (ROOT / "splits" / "acdc_train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    valid = {l.strip() for l in (ROOT / "splits" / "acdc_valid.txt").read_text(encoding="utf-8").splitlines() if l.strip()}
    sub = full[::4]
    assert len(sub) == 300 and sub[0] == full[0] and sub[1] == full[4] and sub[-1] == full[1196]
    assert not set(sub) & valid and not any({"val", "test"} & set(p.split("/")) for p in sub)


def test_adapt_script_has_exact_method_and_no_references_to_decision_log():
    src = (ROOT / "scripts" / "adapt_bn.py").read_text(encoding="utf-8")
    assert '"exact"' in src and "main_exact" in src and "A.adapt_exact" in src and "A.verify_exact" in src
    for rel in ("scripts/adapt_bn.py", "src/engine/adabn.py", "configs/adapt_bn_exact.yaml",
                "configs/eval_b1x_adabn_exact_acdc_valid.yaml", "tests/test_adabn_exact.py"):
        assert "D" + "-0" not in (ROOT / rel).read_text(encoding="utf-8"), rel


# --- ghi thống kê: unverified -> bn_stats.pt chỉ khi S7 đạt ---
def _adapted_stats():
    net, data = _net(), _data()
    _, stats, _, _ = A.adapt_exact(net, lambda: iter(data), ident)
    return stats, data


def _verifier(data, wrong_stats=None):
    def verify(path):
        net = _net()
        A.load_bn_stats(net, path)
        if wrong_stats is not None:  # tiêm thống kê sai vào BN b4 trước khi kiểm
            A.load_bn_stats(net, wrong_stats)
        return A.verify_exact(net, lambda: iter(data), ident)
    return verify


def test_publish_s7_pass_renames_to_final(tmp_path):
    stats, data = _adapted_stats()
    logs = []
    final, sha, s7 = A.publish_verified(stats, tmp_path / "d", {"k": "v"}, _verifier(data), 1e-5, log=logs.append)
    assert final == tmp_path / "d" / "bn_stats.pt" and final.is_file()
    assert not (tmp_path / "d" / "bn_stats.unverified.pt").exists()
    assert not list((tmp_path / "d").glob("*.tmp")) and A.sha256_file(final) == sha and s7["max_rel"] < 1e-5
    other = _net(seed=1)
    A.load_bn_stats(other, final)  # nạp strict được
    assert A.stats_equal(A.extract_bn_stats(other), stats)


def test_publish_s7_fail_keeps_unverified_and_exits_nonzero(tmp_path):
    stats, data = _adapted_stats()
    bad = A.extract_bn_stats(_net())
    bad["b4"]["running_var"] = bad["b4"]["running_var"] * 5.0  # thống kê sai ở một BN
    logs, failed = [], []
    with pytest.raises(SystemExit) as e:
        A.publish_verified(stats, tmp_path / "d", {}, _verifier(data, wrong_stats=_inject(stats, bad)), 1e-5,
                           log=logs.append, on_fail=lambda s7, sha: failed.append((s7["max_rel"], sha)))
    assert e.value.code not in (0, None) and e.value.code == A.EXIT_S7_FAILED
    assert not (tmp_path / "d" / "bn_stats.pt").exists() and (tmp_path / "d" / "bn_stats.unverified.pt").is_file()
    assert any("CẦN HỎI" in l for l in logs) and len(failed) == 1 and failed[0][0] > 1e-5


def _inject(stats, bad):
    out = {n: {k: v.clone() for k, v in d.items()} for n, d in stats.items()}
    out["b4"] = bad["b4"]
    return out


def test_publish_s7_fail_with_tiny_tolerance(tmp_path):
    stats, data = _adapted_stats()
    with pytest.raises(SystemExit) as e:
        A.publish_verified(stats, tmp_path / "d", {}, lambda p: {"max_rel": 1e-3, "worst_bn": "b0"}, 1e-12)
    assert e.value.code == A.EXIT_S7_FAILED
    assert (tmp_path / "d" / "bn_stats.unverified.pt").is_file() and not (tmp_path / "d" / "bn_stats.pt").exists()


@pytest.mark.parametrize("existing", ["bn_stats.pt", "bn_stats.unverified.pt"])
def test_refuses_when_target_has_either_file(tmp_path, existing):
    stats, data = _adapted_stats()
    d = tmp_path / "d"
    d.mkdir()
    (d / existing).write_bytes(b"x")
    with pytest.raises(SystemExit):
        A.check_exact_target_free(d)
    called = []
    with pytest.raises(SystemExit):
        A.publish_verified(stats, d, {}, lambda p: called.append(1) or {"max_rel": 0.0}, 1e-5)
    assert called == [] and (d / existing).read_bytes() == b"x"  # không đụng file cũ, không chạy S7
    assert sorted(p.name for p in d.iterdir()) == [existing]


def test_target_free_when_empty_or_missing(tmp_path):
    A.check_exact_target_free(tmp_path / "chua_co")
    (tmp_path / "d").mkdir()
    A.check_exact_target_free(tmp_path / "d")


def test_s3_branch_does_not_write_target_dir():
    src = (ROOT / "scripts" / "adapt_bn.py").read_text(encoding="utf-8")
    body = src[src.index("def main_exact"):src.index("def main():")]
    assert "if not a.check_determinism:" in body and "check_exact_target_free" in body
    i_s3, i_pub = body.index("if a.check_determinism:"), body.index("publish_verified")
    seg = body[i_s3:body.index("        return\n", i_s3)]
    assert "save_bn_stats" not in seg and "publish_verified" not in seg and i_s3 < i_pub
