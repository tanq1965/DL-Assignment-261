"""Huấn luyện B2 (chỉ affine của 54 BN trên đường forward) và B3 (chỉ SegmentHead chính), backbone đóng băng.

Thiết kế ghi trước (không đổi sau khi thấy kết quả):
- B2: tham số train = weight và bias của 54 BN trên đường forward ở aux_mode='eval' (15.792 tham số, 108 tensor).
  Toàn mạng ở eval: BN dùng thống kê của checkpoint (không cập nhật), Dropout của head tắt. Gradient đi qua toàn mạng.
- B3: tham số train = SegmentHead chính (head.*: 300.307 tham số, 5 tensor). Backbone (detail, segment, bga) ở eval và
  chạy dưới torch.no_grad; head ở train (Dropout bật, BN dùng thống kê batch và cập nhật running stats).
- Loss: cross-entropy ignore_label trên logits chính (không dùng đầu phụ). Adam, weight decay 0, LR giảm kiểu poly 0,9 về 0
  theo từng bước. Mô hình phải có aux_mode='eval' (như load_eval_model) để forward chỉ trả logits chính.

Tái lập: DataLoader mỗi epoch dựng với seed epoch_seed(seed, epoch) (shuffle, RNG của dataset và của từng worker), và RNG
của torch được đặt theo epoch_seed(seed, epoch) đầu mỗi epoch (Dropout của head ở B3). Resume chỉ ở ranh giới epoch.
"""
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm

from src.data.acdc_dataset import make_loader
from src.models.build import AUX_RE

METHODS = ("b2", "b3")
HEAD_BN_BUFFERS = ("head.conv.bn.running_mean", "head.conv.bn.running_var", "head.conv.bn.num_batches_tracked")
OVERFIT_RATIO_MAX = {"b2": 0.9, "b3": 0.2}      # thiết kế ghi trước: loss cuối <= tỉ lệ x loss đầu (B2 thêm: không NaN)
VALID_NOTE = ("best_valid_miou là mIoU acdc_valid của checkpoint tốt nhất; acdc_valid vừa dùng để chọn checkpoint vừa để "
              "báo số, nên con số này lạc quan với chính tập valid. Tập test đánh giá riêng một lần ở cuối.")


def _check_method(method):
    if method not in METHODS:
        raise ValueError(f"phương pháp không hỗ trợ: {method!r} (chỉ {METHODS})")


def forward_bn_names(net):
    return [n for n, m in net.named_modules() if isinstance(m, _BatchNorm) and not AUX_RE.match(n)]


def expected_trainable_names(net, method):
    """Tập tên tham số được train của phương pháp."""
    _check_method(method)
    if method == "b2":
        return {f"{n}.{k}" for n in forward_bn_names(net) for k in ("weight", "bias")}
    return {n for n, _ in net.named_parameters() if n.startswith("head.")}


def select_trainable(net, method):
    """Đặt requires_grad=True đúng cho tập tham số của phương pháp, False cho phần còn lại. Trả danh sách tên (thứ tự mô hình)."""
    names = expected_trainable_names(net, method)
    out = []
    for n, p in net.named_parameters():
        p.requires_grad_(n in names)
        if n in names:
            out.append(n)
    return out


def set_modes(net, method):
    """Đặt chế độ train/eval theo thiết kế; trả mô tả để ghi log và metrics."""
    _check_method(method)
    net.eval()
    if method == "b2":
        return {"bn": "eval", "dropout": "off"}
    net.head.train()
    return {"backbone": "eval+no_grad", "head": "train"}


def forward_logits(net, x, method):
    """Logits chính [N, C, H, W]. B3: detail/segment/bga chạy dưới no_grad (cùng thứ tự với BiSeNetV2.forward), rồi head."""
    _check_method(method)
    if getattr(net, "aux_mode", None) != "eval":
        raise RuntimeError("mô hình phải có aux_mode='eval' (dựng như load_eval_model)")
    if method == "b2":
        return net(x)[0]
    with torch.no_grad():
        feat_d = net.detail(x)
        feat_s = net.segment(x)[-1]
        feat_head = net.bga(feat_d, feat_s)
    return net.head(feat_head)


def make_optimizer(net, method, lr):
    """Adam, weight decay 0, chỉ trên tham số được train (cần gọi select_trainable trước)."""
    names = expected_trainable_names(net, method)
    params = [p for n, p in net.named_parameters() if n in names and p.requires_grad]
    if not params:
        raise RuntimeError("không có tham số nào được train (gọi select_trainable trước)")
    return torch.optim.Adam(params, lr=lr, weight_decay=0)


def set_lr(opt, lr):
    for g in opt.param_groups:
        g["lr"] = lr


def poly_lr(lr0, it, max_it, power=0.9):
    if it >= max_it:
        return 0.0
    return lr0 * (1 - it / max_it) ** power


def steps_per_epoch(n_images, batch_size):
    return math.ceil(n_images / batch_size)


def max_iters(epochs, n_images, batch_size):
    return epochs * steps_per_epoch(n_images, batch_size)


def epoch_seed(seed, epoch):
    """Seed cho DataLoader và RNG torch của một epoch; khác nhau cho mọi (seed, epoch) với epoch < 100000."""
    return (int(seed) + 1) * 100_000 + int(epoch)


def epoch_loader(ds, batch_size, seed, epoch, num_workers):
    """DataLoader của một epoch: shuffle, RNG dataset và worker đều theo epoch_seed(seed, epoch)."""
    return make_loader(ds, batch_size, True, epoch_seed(seed, epoch), num_workers=num_workers)


def train_step(net, method, opt, x, y, ignore_label):
    """Một bước: loss CE trên logits chính, backward, Adam. Trả loss (trước cập nhật)."""
    logits = forward_logits(net, x, method)
    loss = F.cross_entropy(logits, y, ignore_index=ignore_label)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach())


def format_lr(lr):
    m, e = f"{float(lr):e}".split("e")
    m = m.rstrip("0").rstrip(".")
    return f"{m}e{int(e)}"


def run_id(method, lr, seed):
    _check_method(method)
    return f"{method}_lr{format_lr(lr)}_s{int(seed)}"


def _state_keys(net, method):
    keys = set(expected_trainable_names(net, method))
    if method == "b3":
        keys |= set(HEAD_BN_BUFFERS)
    return keys


def trainable_state(net, method):
    """Tensor cần lưu: tham số được train (+ 3 buffer BN của head với B3), bản sao CPU, theo thứ tự state_dict."""
    keys = _state_keys(net, method)
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if k in keys}


def load_finetuned(net, state, method):
    """Nạp strict: tập khoá phải đúng bằng tập của phương pháp, shape phải khớp; lỗi thì RuntimeError."""
    keys = _state_keys(net, method)
    missing, extra = sorted(keys - set(state)), sorted(set(state) - keys)
    if missing or extra:
        raise RuntimeError(f"tham số {method} không khớp: thiếu={missing[:5]} thừa={extra[:5]}")
    sd = net.state_dict()
    for k, v in state.items():
        if tuple(sd[k].shape) != tuple(v.shape):
            raise RuntimeError(f"shape lệch ở {k}: {tuple(sd[k].shape)} vs {tuple(v.shape)}")
    with torch.no_grad():
        for k, v in state.items():
            sd[k].copy_(v.to(sd[k].device, sd[k].dtype))


def checkpoint_state(net, opt, method, step, epoch, extra=None):
    rng = {"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        rng["cuda"] = torch.cuda.get_rng_state_all()
    return {"method": method, "state": trainable_state(net, method), "opt": opt.state_dict(),
            "step": int(step), "epoch": int(epoch), "extra": extra, "rng": rng}


def restore_checkpoint(net, opt, ckpt, method):
    if ckpt.get("method") != method:
        raise ValueError(f"checkpoint của {ckpt.get('method')!r}, không phải {method!r}")
    load_finetuned(net, ckpt["state"], method)
    opt.load_state_dict(ckpt["opt"])
    rng = ckpt.get("rng") or {}
    if "torch" in rng:
        torch.set_rng_state(rng["torch"])
    if "python" in rng:
        random.setstate(rng["python"])
    if "numpy" in rng:
        np.random.set_state(rng["numpy"])
    if "cuda" in rng and torch.cuda.is_available() and torch.cuda.device_count() == len(rng["cuda"]):
        torch.cuda.set_rng_state_all(rng["cuda"])
    return {"step": ckpt["step"], "epoch": ckpt["epoch"], "extra": ckpt.get("extra")}


def save_atomic(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _write_json_atomic(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def overfit_verdict(method, loss_first, loss_last):
    _check_method(method)
    if not (math.isfinite(loss_first) and math.isfinite(loss_last)):
        return False
    return bool(loss_last <= OVERFIT_RATIO_MAX[method] * loss_first)


def train_loop(net, method, train_ds, out_dir, evaluate, *, lr, seed, epochs, eval_epochs, batch_size, num_workers,
               ignore_label, device, gpu, runtime_versions, stop_after_epoch=None, log=None):
    """Huấn luyện một lần chạy, ghi trạng thái vào out_dir (= train_out_dir/<run_id>).

    out_dir/final.json có rồi: không chạy lại, trả nội dung. out_dir/last.pt có rồi: resume từ epoch tiếp theo
    (chỉ nạp last.pt trong out_dir). Sau mỗi epoch ghi last.pt; ở các epoch trong eval_epochs gọi evaluate(net, epoch)
    -> mIoU valid, giữ best_params.pt theo mIoU (hoà: giữ epoch sớm hơn). Dừng sớm sau stop_after_epoch thì trả None."""
    log = log or (lambda m: None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path, last_path, best_path = out_dir / "final.json", out_dir / "last.pt", out_dir / "best_params.pt"
    if final_path.exists():
        log(f"{out_dir.name}: đã xong (final.json), bỏ qua")
        return json.loads(final_path.read_text(encoding="utf-8"))
    net.to(device)
    select_trainable(net, method)
    opt = make_optimizer(net, method, lr)
    modes = set_modes(net, method)
    n_steps = steps_per_epoch(len(train_ds), batch_size)
    total_steps = epochs * n_steps
    step, start_epoch, best, history = 0, 1, None, []
    if last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)   # chỉ nạp last.pt trong out_dir
        info = restore_checkpoint(net, opt, ck, method)
        step, start_epoch = info["step"], info["epoch"] + 1
        best, history = info["extra"]["best"], list(info["extra"]["history"])
        log(f"{out_dir.name}: resume sau epoch {info['epoch']} (bước {step})")
    for epoch in range(start_epoch, epochs + 1):
        torch.manual_seed(epoch_seed(seed, epoch))
        set_modes(net, method)
        losses = []
        for x, y in epoch_loader(train_ds, batch_size, seed, epoch, num_workers):
            x, y = x.to(device), y.to(device)
            set_lr(opt, poly_lr(lr, step, total_steps))
            losses.append(train_step(net, method, opt, x, y, ignore_label))
            step += 1
        log(f"{out_dir.name}: epoch {epoch}/{epochs} bước {step}/{total_steps} loss trung bình={sum(losses)/max(len(losses), 1):.4f}")
        if epoch in eval_epochs:
            miou = float(evaluate(net, epoch))
            history.append({"epoch": epoch, "miou": miou})
            log(f"{out_dir.name}: eval epoch {epoch} mIoU valid={miou:.6f}")
            if best is None or miou > best["miou"]:
                best = {"miou": miou, "epoch": epoch}
                save_atomic({"method": method, "state": trainable_state(net, method),
                             "meta": {"epoch": epoch, "miou": miou, "lr": float(lr), "seed": int(seed),
                                      "run_id": out_dir.name}}, best_path)
        save_atomic(checkpoint_state(net, opt, method, step, epoch, extra={"best": best, "history": history}), last_path)
        if stop_after_epoch is not None and epoch >= stop_after_epoch and epoch < epochs:
            log(f"{out_dir.name}: dừng sau epoch {epoch} (stop_after_epoch)")
            return None
    final = {"done": True, "method": method, "lr": float(lr), "seed": int(seed), "epochs": int(epochs),
             "eval_epochs": list(eval_epochs), "batch_size": int(batch_size), "num_workers": int(num_workers),
             "steps": int(step), "best_valid_miou": None if best is None else best["miou"],
             "best_epoch": None if best is None else best["epoch"], "history": history, "gpu": gpu,
             "runtime_versions": runtime_versions, "modes": modes, "note": VALID_NOTE}
    _write_json_atomic(final, final_path)
    return json.loads(json.dumps(final))
