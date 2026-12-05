"""Test cho src/engine/finetune.py (B2, B3). Giá trị kỳ vọng lấy từ thiết kế ghi trước, không lấy từ việc chạy mã:
B2 = weight/bias của 54 BN trên đường forward (15.792 tham số, 108 tensor); B3 = SegmentHead chính (300.307 tham số,
5 tensor); poly lr0 * (1 - it/max_it)^0.9 với max_it = 16 * 599; tham số đóng băng không đổi từng bit sau một bước."""
import math
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.data.acdc_dataset import ACDCDataset
from src.data.acdc_listing import gt_path_for
from src.engine import finetune as FT
from src.engine.config import load_config
from src.models.build import AUX_RE, build_model

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "base.yaml")
HM = CFG["model"]["head_mid_chan"]
IGN = CFG["ignore_label"]

B2_N_PARAMS, B2_N_TENSORS = 15_792, 108
B3_N_PARAMS, B3_N_TENSORS = 300_307, 5
B3_NAMES = {"head.conv.conv.weight", "head.conv.bn.weight", "head.conv.bn.bias",
            "head.conv_out.1.weight", "head.conv_out.1.bias"}


def make_net(seed=0):
    """Như load_eval_model nhưng không cần checkpoint: dựng ở train (có 4 đầu phụ), trọng số ngẫu nhiên cố định,
    rồi aux_mode='eval' (forward chỉ ra logits chính)."""
    torch.manual_seed(seed)
    net = build_model(CFG["num_classes"], "train", HM)
    net.aux_mode = "eval"
    return net


def fake_batch(seed=0, n=2, h=64, w=128):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, h, w, generator=g)
    y = torch.randint(0, CFG["num_classes"], (n, h, w), generator=g)
    y[:, :4, :] = IGN                     # có điểm ảnh ignore
    return x, y


def snapshot(net):
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def forward_bn_names(net):
    return [n for n, m in net.named_modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and not AUX_RE.match(n)]


# ---------------------------------------------------------------- tập tham số được train
def test_b2_trainable_set_counts_and_names():
    net = make_net()
    names = FT.select_trainable(net, "b2")
    params = dict(net.named_parameters())
    assert len(names) == B2_N_TENSORS and len(set(names)) == B2_N_TENSORS
    assert sum(params[n].numel() for n in names) == B2_N_PARAMS
    expected = {f"{b}.{k}" for b in forward_bn_names(net) for k in ("weight", "bias")}
    assert len(forward_bn_names(net)) == 54 and set(names) == expected == FT.expected_trainable_names(net, "b2")
    assert {n for n, p in net.named_parameters() if p.requires_grad} == expected
    assert not any(AUX_RE.match(n) for n in names)


def test_b3_trainable_set_counts_and_names():
    net = make_net()
    names = FT.select_trainable(net, "b3")
    params = dict(net.named_parameters())
    assert len(names) == B3_N_TENSORS and set(names) == B3_NAMES == FT.expected_trainable_names(net, "b3")
    assert sum(params[n].numel() for n in names) == B3_N_PARAMS
    assert {n for n, p in net.named_parameters() if p.requires_grad} == B3_NAMES


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        FT.select_trainable(make_net(), "b4")


def test_optimizer_is_adam_wd0_only_trainable():
    for method, n in (("b2", B2_N_PARAMS), ("b3", B3_N_PARAMS)):
        net = make_net()
        FT.select_trainable(net, method)
        opt = FT.make_optimizer(net, method, 1e-3)
        assert type(opt) is torch.optim.Adam
        assert all(g["weight_decay"] == 0 for g in opt.param_groups) and all(g["lr"] == 1e-3 for g in opt.param_groups)
        assert sum(p.numel() for g in opt.param_groups for p in g["params"]) == n
        assert all(p.requires_grad for g in opt.param_groups for p in g["params"])


# ---------------------------------------------------------------- chế độ BN/Dropout
def test_b2_modes_whole_net_eval_dropout_off():
    net = make_net()
    info = FT.set_modes(net, "b2")
    assert not any(m.training for m in net.modules())          # toàn mạng eval: BN dùng thống kê checkpoint, Dropout tắt
    assert info["bn"] == "eval" and info["dropout"] == "off"


def test_b3_modes_backbone_eval_head_train():
    net = make_net()
    info = FT.set_modes(net, "b3")
    for part in ("detail", "segment", "bga"):
        assert not any(m.training for m in getattr(net, part).modules()), part
    assert all(m.training for m in net.head.modules())
    assert info["backbone"] == "eval+no_grad" and info["head"] == "train"


def test_b3_split_forward_equals_full_forward_in_eval():
    net = make_net()
    FT.select_trainable(net, "b3")
    net.eval()                                                   # so sánh khi head cũng ở eval (Dropout tắt)
    x, _ = fake_batch()
    with torch.no_grad():
        ref = net(x)[0]
        out = FT.forward_logits(net, x, "b3")
    assert torch.equal(out, ref) and out.shape == (2, CFG["num_classes"], 64, 128)


def test_b3_backbone_runs_without_graph():
    net = make_net()
    FT.select_trainable(net, "b3")
    FT.set_modes(net, "b3")
    x, _ = fake_batch()
    out = FT.forward_logits(net, x, "b3")
    assert out.requires_grad
    out.sum().backward()
    assert all(p.grad is None for n, p in net.named_parameters() if not n.startswith("head."))


# ---------------------------------------------------------------- một bước: đóng băng không đổi từng bit
@pytest.mark.parametrize("method", ["b2", "b3"])
def test_frozen_unchanged_after_one_step(method):
    net = make_net()
    FT.select_trainable(net, method)
    FT.set_modes(net, method)
    opt = FT.make_optimizer(net, method, 1e-3)
    before = snapshot(net)
    x, y = fake_batch()
    loss = FT.train_step(net, method, opt, x, y, IGN)
    assert math.isfinite(loss)
    after = net.state_dict()
    train = FT.expected_trainable_names(net, method)
    params = {n for n, _ in net.named_parameters()}
    for k in params - train:
        assert torch.equal(before[k], after[k]), k                         # tham số đóng băng: bằng từng bit
    assert any(not torch.equal(before[k], after[k]) for k in train)        # ít nhất một tham số train đổi
    buffers = [k for k in after if k not in params]
    if method == "b2":
        for k in buffers:                                                  # BN eval: thống kê không đổi
            assert torch.equal(before[k], after[k]), k
    else:
        head_buf = {"head.conv.bn.running_mean", "head.conv.bn.running_var", "head.conv.bn.num_batches_tracked"}
        for k in set(buffers) - head_buf:
            assert torch.equal(before[k], after[k]), k
        assert not torch.equal(before["head.conv.bn.running_mean"], after["head.conv.bn.running_mean"])
        assert int(after["head.conv.bn.num_batches_tracked"]) == int(before["head.conv.bn.num_batches_tracked"]) + 1
    assert all(p.grad is None for n, p in net.named_parameters() if n not in train)


def test_train_step_uses_main_logits_ce_ignore():
    net = make_net()
    FT.select_trainable(net, "b2")
    FT.set_modes(net, "b2")
    opt = FT.make_optimizer(net, "b2", 0.0)                     # lr 0: chỉ so loss
    x, y = fake_batch()
    with torch.no_grad():
        ref = float(torch.nn.functional.cross_entropy(net(x)[0], y, ignore_index=IGN))
    assert FT.train_step(net, "b2", opt, x, y, IGN) == pytest.approx(ref, rel=1e-6)


# ---------------------------------------------------------------- lịch LR và số bước
def test_steps_and_max_iters_from_design():
    assert FT.steps_per_epoch(1198, 2) == 599
    assert FT.max_iters(16, 1198, 2) == 16 * 599 == 9584


def test_poly_lr_formula():
    max_it = 16 * 599
    for lr0 in (1e-3, 1e-4):
        assert FT.poly_lr(lr0, 0, max_it) == pytest.approx(lr0)
        for it in (1, 599, 4792, 9000, max_it - 1):
            assert FT.poly_lr(lr0, it, max_it) == pytest.approx(lr0 * (1 - it / max_it) ** 0.9, rel=1e-12)
        assert FT.poly_lr(lr0, max_it, max_it) == 0.0


def test_set_lr_applies_to_all_groups():
    net = make_net()
    FT.select_trainable(net, "b3")
    opt = FT.make_optimizer(net, "b3", 1e-3)
    FT.set_lr(opt, 2.5e-4)
    assert all(g["lr"] == 2.5e-4 for g in opt.param_groups)


# ---------------------------------------------------------------- seed DataLoader theo (seed, epoch)
def test_epoch_seed_deterministic_and_distinct():
    seeds = {(s, e): FT.epoch_seed(s, e) for s in (0, 1, 2) for e in range(16)}
    assert len(set(seeds.values())) == len(seeds)
    assert FT.epoch_seed(1, 5) == FT.epoch_seed(1, 5)


def _tiny_acdc(tmp_path, n=6):
    rel = []
    for k in range(n):
        r = f"rgb_anon/fog/train/GOPR0001/GOPR0001_frame_{k:06d}_rgb_anon.png"
        (tmp_path / r).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / gt_path_for(r)).parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(k)
        cv2.imwrite(str(tmp_path / r), rng.integers(0, 255, (24, 48, 3), dtype=np.uint8))
        cv2.imwrite(str(tmp_path / gt_path_for(r)), rng.integers(0, 19, (24, 48), dtype=np.uint8))
        rel.append(r)
    lst = tmp_path / "train.txt"
    lst.write_text("\n".join(rel) + "\n", encoding="utf-8")
    data = dict(CFG["data"], crop_size=[16, 32])
    return ACDCDataset(tmp_path, lst, data, "train", seed=0, ignore_label=IGN)


def _first_batch(loader):
    x, y = next(iter(loader))
    return x.clone(), y.clone()


@pytest.mark.parametrize("num_workers", [0, 2])
def test_epoch_loader_same_seed_epoch_same_batches_and_differs_across_epochs(tmp_path, num_workers):
    # num_workers=2: mỗi epoch dựng worker mới; nếu worker được reseed bằng cùng một seed ở mọi epoch thì chuỗi
    # augmentation lặp lại giữa các epoch (lỗi đã phát hiện). Seed theo (seed, epoch) phải tránh điều đó.
    ds = _tiny_acdc(tmp_path)
    a = _first_batch(FT.epoch_loader(ds, 2, 0, 3, num_workers))
    b = _first_batch(FT.epoch_loader(ds, 2, 0, 3, num_workers))
    c = _first_batch(FT.epoch_loader(ds, 2, 0, 4, num_workers))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(a[0], c[0])


# ---------------------------------------------------------------- tên run, lưu, resume
def test_run_id_fixed_format():
    assert FT.run_id("b2", 1e-3, 0) == "b2_lr1e-3_s0"
    assert FT.run_id("b3", 1e-4, 2) == "b3_lr1e-4_s2"
    assert FT.run_id("b2", 1e-4, 1) == "b2_lr1e-4_s1"
    assert re.fullmatch(r"b[23]_lr1e-[34]_s[012]", FT.run_id("b3", 1e-3, 1))


@pytest.mark.parametrize("method,n_keys", [("b2", B2_N_TENSORS), ("b3", B3_N_TENSORS + 3)])
def test_trainable_state_keys_and_strict_load(method, n_keys):
    src = make_net(1)
    FT.select_trainable(src, method)
    state = FT.trainable_state(src, method)
    assert len(state) == n_keys
    if method == "b3":
        assert {"head.conv.bn.running_mean", "head.conv.bn.running_var", "head.conv.bn.num_batches_tracked"} <= set(state)
    dst = make_net(2)
    FT.load_finetuned(dst, state, method)
    sd = dst.state_dict()
    assert all(torch.equal(sd[k], v) for k, v in state.items())
    bad = dict(state)
    bad.pop(next(iter(bad)))
    with pytest.raises(RuntimeError):
        FT.load_finetuned(make_net(2), bad, method)                         # thiếu khoá
    extra = dict(state, **{"detail.S1.0.conv.weight": sd["detail.S1.0.conv.weight"]})
    with pytest.raises(RuntimeError):
        FT.load_finetuned(make_net(2), extra, method)                       # thừa khoá
    wrong = dict(state)
    k0 = next(k for k in wrong if k.endswith("weight"))
    wrong[k0] = torch.zeros(3)
    with pytest.raises(RuntimeError):
        FT.load_finetuned(make_net(2), wrong, method)                       # sai shape


@pytest.mark.parametrize("method", ["b2", "b3"])
def test_resume_gives_same_result_as_uninterrupted(tmp_path, method):
    x1, y1 = fake_batch(1)
    x2, y2 = fake_batch(2)
    max_it = 4

    def fresh():
        net = make_net(3)
        FT.select_trainable(net, method)
        FT.set_modes(net, method)
        return net, FT.make_optimizer(net, method, 1e-3)

    # liền mạch: 2 bước
    netA, optA = fresh()
    for it, (x, y) in enumerate(((x1, y1), (x2, y2))):
        FT.set_lr(optA, FT.poly_lr(1e-3, it, max_it))
        FT.train_step(netA, method, optA, x, y, IGN)
    # ngắt quãng: 1 bước, lưu, dựng lại từ đầu, nạp, 1 bước
    netB, optB = fresh()
    FT.set_lr(optB, FT.poly_lr(1e-3, 0, max_it))
    FT.train_step(netB, method, optB, x1, y1, IGN)
    path = tmp_path / "last.pt"
    FT.save_atomic(FT.checkpoint_state(netB, optB, method, step=1, epoch=0, extra={"best": None}), path)
    assert path.exists() and not list(tmp_path.glob("*.tmp"))
    netC, optC = fresh()
    info = FT.restore_checkpoint(netC, optC, torch.load(path, map_location="cpu", weights_only=False), method)
    assert info["step"] == 1 and info["epoch"] == 0 and info["extra"] == {"best": None}
    FT.set_lr(optC, FT.poly_lr(1e-3, info["step"], max_it))
    FT.train_step(netC, method, optC, x2, y2, IGN)
    a, c = netA.state_dict(), netC.state_dict()
    assert all(torch.equal(a[k], c[k]) for k in a)                         # bằng từng bit trên CPU


def test_restore_rejects_other_method(tmp_path):
    net = make_net()
    FT.select_trainable(net, "b2")
    FT.set_modes(net, "b2")
    opt = FT.make_optimizer(net, "b2", 1e-3)
    ck = FT.checkpoint_state(net, opt, "b2", step=0, epoch=0)
    net3 = make_net()
    FT.select_trainable(net3, "b3")
    with pytest.raises(ValueError):
        FT.restore_checkpoint(net3, FT.make_optimizer(net3, "b3", 1e-3), ck, "b3")


# ---------------------------------------------------------------- ngưỡng overfit (D-025)
def test_overfit_verdict_thresholds():
    assert FT.overfit_verdict("b3", 2.0, 0.4) is True           # 0,4 <= 0,2 x 2,0
    assert FT.overfit_verdict("b3", 2.0, 0.41) is False
    assert FT.overfit_verdict("b2", 2.0, 1.8) is True           # 1,8 <= 0,9 x 2,0
    assert FT.overfit_verdict("b2", 2.0, 1.81) is False
    assert FT.overfit_verdict("b2", 2.0, float("nan")) is False
    assert FT.overfit_verdict("b3", float("nan"), 0.1) is False
