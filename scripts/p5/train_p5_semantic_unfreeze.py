"""Train method P5 (câu hỏi nghiên cứu: đóng băng CẢ backbone có hạn chế domain adaptation không, đặc
biệt ở night?). MỞ RỘNG P4a Stage 3 (scripts/p4/train_p4a_stage3_acdc_finetune.py) đúng MỘT điểm:
Semantic Branch (model.segment) HOÀN TOÀN trainable thay vì đóng băng, trong khi Detail Branch vẫn
đóng băng (giống P4a) và BN running stats vẫn đông cứng ở CẢ HAI nhánh backbone (detail + segment) —
chỉ affine (weight/bias) của BN trong segment nhận gradient. Cùng data (ACDC train, 1198 ảnh), cùng
batch_size/epochs/aux_weight/save_every_epochs/seed, cùng init_ckpt (Stage 2 = P3a epoch10, KHÔNG PHẢI
checkpoint P4a cuối cùng) như P4a Stage 3 — xem docs/P5_PLAN.md.

Khác P4a: optimizer có 2 param group (lr_semantic=1e-5 cho Semantic Branch, lr_head=1e-4 cho
BGA+head+aux, giữ tỉ lệ 1:10), và freeze_for_p5()/re_freeze_bn() thay cho freeze_backbone() của P1
(không tái dùng được freeze_backbone vì nó đóng băng cả segment).

  python -X utf8 scripts/p5/train_p5_semantic_unfreeze.py \
      --config configs/p5/train_p5_semantic_unfreeze.yaml --overfit-check
  python -X utf8 scripts/p5/train_p5_semantic_unfreeze.py \
      --config configs/p5/train_p5_semantic_unfreeze.yaml --max-steps 30
  python -X utf8 scripts/p5/train_p5_semantic_unfreeze.py \
      --config configs/p5/train_p5_semantic_unfreeze.yaml

Tái dùng tối đa: ACDCDataset(mode="train")/make_loader của A, ce_main_plus_aux của
src/engine/p1/losses.py, VramGuard/require_device/setup_runtime/sha256_file của src/engine/runtime.py —
giống scripts/p4/train_p4a_stage3_acdc_finetune.py. Eval dùng
scripts/p1/eval_p1_weather_consistency.py --model-ckpt <checkpoint của script này> (checkpoint-agnostic,
không cần script eval riêng).

KHÔNG sửa file chung (src/data/acdc_dataset.py, src/data/transforms.py, scripts/eval_model.py, splits/,
scripts/p1/*, scripts/p4/*, configs/p1/*, configs/p3/*, configs/p4/*, runs/ của các phương pháp trước).
"""
import argparse
import random
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                    # scripts/ (chứa _common.py)

from _common import ROOT, load_config, setup_utf8, start_run, write_sample_list  # noqa: E402
from src.data.acdc_dataset import ACDCDataset, make_loader  # noqa: E402
from src.engine.p1.losses import ce_main_plus_aux  # noqa: E402
from src.engine.runtime import VramGuard, require_device, setup_runtime, sha256_file  # noqa: E402
from src.engine.seed import set_seed  # noqa: E402
from src.engine.sysinfo import env_lines  # noqa: E402
from src.models.build import build_model, load_pretrained  # noqa: E402

FROZEN_PARAM_BRANCHES = ("detail",)
TRAINABLE_BRANCHES = ("segment", "bga", "head", "aux2", "aux3", "aux4", "aux5_4")
BN_FROZEN_BRANCHES = ("detail", "segment")  # đông cứng running_mean/running_var ở CẢ HAI nhánh backbone
P4A_CONFIG_PATH = ROOT / "configs" / "p4" / "train_p4a_stage3_acdc_finetune.yaml"


def resolve_init_ckpt(ec):
    raw = ec["init_ckpt"]
    if raw == "CHUA_CHON":
        raise SystemExit(
            "DỪNG: configs/p5/train_p5_semantic_unfreeze.yaml có init_ckpt=CHUA_CHON. "
            "init_ckpt của P5 PHẢI là đúng checkpoint Stage 2 (P3a) mà P4a Stage 3 dùng — xem "
            f"init_ckpt trong {P4A_CONFIG_PATH.relative_to(ROOT).as_posix()}.")
    p = ROOT / raw
    if not p.is_file():
        raise SystemExit(f"DỪNG: init_ckpt không tồn tại: {p}")
    return p


def verify_init_ckpt_matches_p4a(init_ckpt, init_sha, log):
    """P5 PHẢI khởi tạo từ ĐÚNG checkpoint Stage 2 mà P4a Stage 3 dùng, KHÔNG PHẢI checkpoint P4a cuối
    cùng (CLAUDE.md §2 Training pipeline). Đối chiếu sha256 với init_ckpt khai trong config P4a lúc
    chạy, DỪNG nếu lệch -> không phụ thuộc comment tĩnh trong YAML có thể lỗi thời."""
    if not P4A_CONFIG_PATH.is_file():
        log(f"CẢNH BÁO: không thấy {P4A_CONFIG_PATH} để đối chiếu init_ckpt, bỏ qua kiểm tra chéo.")
        return
    p4a_ec = load_config(P4A_CONFIG_PATH)
    p4a_raw = p4a_ec.get("init_ckpt")
    if p4a_raw in (None, "CHUA_CHON"):
        log(f"CẢNH BÁO: {P4A_CONFIG_PATH} chưa điền init_ckpt, bỏ qua kiểm tra chéo.")
        return
    p4a_ckpt = ROOT / p4a_raw
    if not p4a_ckpt.is_file():
        log(f"CẢNH BÁO: init_ckpt của P4a không tồn tại ({p4a_ckpt}), bỏ qua kiểm tra chéo.")
        return
    p4a_sha = sha256_file(p4a_ckpt)
    if p4a_sha != init_sha:
        raise SystemExit(
            "DỪNG: init_ckpt của P5 KHÁC init_ckpt Stage 2 của P4a Stage 3 "
            f"(P5 sha256={init_sha}, P4a sha256={p4a_sha}, P4a init_ckpt={p4a_raw}). "
            "P5 phải khởi tạo từ ĐÚNG checkpoint Stage 2 (P3a), không phải checkpoint khác.")
    log(f"đối chiếu init_ckpt với P4a Stage 3 ({p4a_raw}): sha256 KHỚP ({p4a_sha})")


def freeze_for_p5(model):
    """Đóng băng Detail Branch (requires_grad=False, giống P4a); Semantic Branch (model.segment)
    HOÀN TOÀN trainable (requires_grad=True, bao gồm affine BN) — KHÁC P4a (đóng băng cả segment).
    BGA/head/aux giữ trainable như P4a. Gọi MỘT LẦN sau khi nạp checkpoint; gọi lại re_freeze_bn(model)
    sau MỖI lần model.train() được gọi thêm (yêu cầu CLAUDE.md §3: "Verify freezing behavior after
    every model.train() call"), vì model.train() đặt lại training=True đệ quy cho MỌI submodule, xoá
    tác dụng đông cứng BN running stats của detail+segment."""
    for p in model.detail.parameters():
        p.requires_grad_(False)
    for p in model.segment.parameters():
        p.requires_grad_(True)
    re_freeze_bn(model)


def re_freeze_bn(model):
    """model.train() ở TOP-LEVEL (model.training=True để đầu aux hoạt động đúng, CLAUDE.md §3), rồi
    .eval() RIÊNG cho detail+segment để đông cứng running_mean/running_var của CẢ HAI nhánh backbone.
    KHÔNG đụng requires_grad: BN ở eval mode vẫn backprop bình thường qua affine transform (weight *
    normalized + bias) khi parameters().requires_grad=True và đầu vào nằm trong đồ thị autograd — đây
    là cách Semantic Branch vừa đông cứng running stats vừa nhận gradient cho affine, KHÔNG cần
    torch.no_grad()/detach (CLAUDE.md §3 cấm wrap Semantic Branch forward trong no_grad/detach)."""
    model.train()
    for name in BN_FROZEN_BRANCHES:
        getattr(model, name).eval()


def trainable_param_counts(model):
    branches = FROZEN_PARAM_BRANCHES + TRAINABLE_BRANCHES
    return {name: sum(p.numel() for p in getattr(model, name).parameters() if p.requires_grad)
            for name in branches}


def param_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable, total - trainable


def build_param_groups(model, lr_semantic, lr_head):
    """2 param group: Semantic Branch (lr_semantic) và BGA+head+aux (lr_head). Detail Branch KHÔNG có
    trong optimizer (CLAUDE.md §4 "Detail Branch: excluded from optimizer")."""
    semantic = list(model.segment.parameters())
    head_bga_aux = []
    for name in ("bga", "head", "aux2", "aux3", "aux4", "aux5_4"):
        head_bga_aux += list(getattr(model, name).parameters())
    assert semantic and all(p.requires_grad for p in semantic), "Semantic Branch phải trainable"
    assert head_bga_aux and all(p.requires_grad for p in head_bga_aux), "BGA/head/aux phải trainable"
    n_opt = sum(p.numel() for p in semantic) + sum(p.numel() for p in head_bga_aux)
    n_model_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_opt == n_model_trainable, (
        f"param group thiếu/thừa tham số: optimizer={n_opt} model.requires_grad={n_model_trainable}")
    return [
        {"params": semantic, "lr": lr_semantic, "name": "semantic"},
        {"params": head_bga_aux, "lr": lr_head, "name": "bga_head_aux"},
    ]


def step_loss(model, x, y, ign, aux_weight):
    outs = model(x)
    return ce_main_plus_aux(outs, y, ign, aux_weight)


def run_overfit_check(model, opt, cfg, ec, lg, paths, guard, dev):
    sample = ROOT / paths["data_sample_dir"]
    if not sample.exists():
        raise SystemExit(f"DỪNG: thiếu {sample} (cần cho --overfit-check)")
    oc = ec["overfit_check"]
    with tempfile.TemporaryDirectory() as td:
        lst = Path(td) / "sample.txt"
        rel = write_sample_list(sample, lst)
        ds = ACDCDataset(sample, lst, cfg["data"], mode="train", seed=cfg["seed"], ignore_label=cfg["ignore_label"])
        idx = sorted(random.Random(cfg["seed"]).sample(range(len(ds)), oc["batch_size"]))
        lg.log("ảnh trong batch: " + ", ".join(Path(rel[i]).name for i in idx))
        items = [ds[i] for i in idx]  # lấy MỘT lần rồi giữ nguyên (như overfit_one_batch.py)
    x = torch.stack([it[0] for it in items]).to(dev)
    y = torch.stack([it[1] for it in items]).to(dev)
    lg.log(f"batch: x={tuple(x.shape)}, y={tuple(y.shape)}")

    ign, aux_w = cfg["ignore_label"], ec["aux_weight"]
    steps = oc["steps"]
    losses = []
    for step in range(steps):
        loss = step_loss(model, x, y, ign, aux_w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss))
        if guard is not None:
            guard.check(step + 1)
        if (step + 1) % oc["log_every"] == 0 or step + 1 == steps:
            lg.log(f"bước {step+1}/{steps} loss={losses[-1]:.4f}")
    first, last = losses[0], losses[-1]
    ratio = last / first
    passed = last <= oc["loss_ratio_threshold"] * first
    lg.log(f"overfit-check: loss đầu={first:.4f} loss cuối={last:.4f} tỉ lệ={ratio:.4f} "
           f"(ngưỡng {oc['loss_ratio_threshold']}) -> {'ĐẠT' if passed else 'KHÔNG ĐẠT'}")
    lg.save_metrics({"overfit_check": True, "loss_first": first, "loss_last": last, "ratio": ratio,
                     "passed": passed, "losses": losses, "batch_images": [Path(rel[i]).name for i in idx]})


def run_training(model, opt, cfg, ec, lg, paths, guard, dev, max_steps=None):
    """max_steps: khác None -> dừng SỚM sau đúng ngần ấy bước (có thể giữa epoch), dùng để đo thời
    gian/VRAM thật trên dữ liệu thật trước khi chốt ec['epochs'] cho lần train đầy đủ (KHÔNG phải một
    lần train thật — xem docstring --max-steps ở main())."""
    root = paths["acdc_trainval_root"]
    ds = ACDCDataset(root, ROOT / ec["list"], cfg["data"], mode="train", seed=cfg["seed"],
                      ignore_label=cfg["ignore_label"])
    assert len(ds) == ec["expected_n_images"], f"{len(ds)} ảnh != {ec['expected_n_images']}"
    lg.log(f"{len(ds)} ảnh từ {ec['list']} (không weather augmentation)")
    loader = make_loader(ds, ec["batch_size"], True, cfg["seed"], num_workers=cfg["data"]["num_workers"])
    steps_per_epoch = len(loader)
    lg.log(f"steps_per_epoch={steps_per_epoch} (batch_size={ec['batch_size']})")

    ign, aux_w = cfg["ignore_label"], ec["aux_weight"]
    save_every = ec.get("save_every_epochs", 0)
    losses, step = [], 0
    t0 = time.perf_counter()
    stopped_early = False
    for epoch in range(1, ec["epochs"] + 1):
        epoch_losses = []
        for x, y in loader:
            step += 1
            x, y = x.to(dev), y.to(dev)
            loss = step_loss(model, x, y, ign, aux_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss))
            epoch_losses.append(float(loss))
            if guard is not None:
                guard.check(step)
            if step % ec["log_every"] == 0:
                lg.log(f"epoch {epoch}/{ec['epochs']} bước {step} loss={losses[-1]:.4f} "
                       f"{time.perf_counter()-t0:.1f}s")
            if max_steps is not None and step >= max_steps:
                stopped_early = True
                break
        if stopped_early:
            elapsed = time.perf_counter() - t0
            lg.log(f"DỪNG SỚM (--max-steps={max_steps}) ở bước {step} giữa epoch {epoch}: "
                   f"{elapsed:.1f}s cho {step} bước -> ước lượng {elapsed/step*steps_per_epoch:.1f}s/epoch "
                   f"({steps_per_epoch} bước/epoch). ĐÂY LÀ ĐO THỜI GIAN, KHÔNG PHẢI CHECKPOINT DÙNG ĐỂ EVAL.")
            break
        lg.log(f"hết epoch {epoch}/{ec['epochs']}: loss trung bình epoch="
               f"{sum(epoch_losses)/len(epoch_losses):.4f} ({time.perf_counter()-t0:.1f}s)")
        if save_every and epoch % save_every == 0 and epoch != ec["epochs"]:
            p = lg.dir / f"model_epoch{epoch}.pt"
            torch.save(model.state_dict(), p)
            lg.log(f"đã ghi checkpoint tạm {p} sha256={sha256_file(p)}")
    return losses, step, steps_per_epoch


def main():
    setup_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "p5" / "train_p5_semantic_unfreeze.yaml"))
    ap.add_argument("--overfit-check", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="'train ngắn': dừng sớm sau N bước trên DỮ LIỆU THẬT (acdc_train, không phải "
                         "batch cố định của --overfit-check), để đo thời gian/epoch + VRAM thật trước khi "
                         "chốt epochs cho train dài. Checkpoint sinh ra (model_partial.pt) KHÔNG dùng để eval.")
    a = ap.parse_args()
    ec = load_config(a.config)
    base_path = ROOT / "configs" / "base.yaml"
    cfg = load_config(base_path)
    assert ec["optimizer"] == "AdamW", "chỉ hỗ trợ AdamW"
    init_ckpt = resolve_init_ckpt(ec)
    set_seed(cfg["seed"])
    suffix = "_overfit_check" if a.overfit_check else (f"_timing_{a.max_steps}steps" if a.max_steps else "")
    name = ec["name"] + suffix
    lg, paths = start_run(name, a.config, cfg["seed"], extra_configs=[base_path])
    for l in env_lines():
        lg.log(l)
    setup_runtime(cfg["runtime"]["deterministic"], log=lg.log)
    dev = require_device(ec["device"])

    orig_ckpt = ROOT / paths["pretrained_ckpt"]
    orig_sha = sha256_file(orig_ckpt)
    init_sha = sha256_file(init_ckpt)
    lg.log(f"checkpoint B0 gốc (chỉ để đối chiếu, KHÔNG nạp)={paths['pretrained_ckpt']} sha256={orig_sha}")
    lg.log(f"init_ckpt Stage 2 (P5, ĐƯỢC nạp)={init_ckpt.relative_to(ROOT).as_posix()} sha256={init_sha}")
    verify_init_ckpt_matches_p4a(init_ckpt, init_sha, lg.log)
    hm = cfg["model"]["head_mid_chan"]
    model = build_model(cfg["num_classes"], "train", hm)
    load_pretrained(model, init_ckpt, strict=True)
    model.to(dev)
    freeze_for_p5(model)

    total, trainable, frozen = param_counts(model)
    per_branch = trainable_param_counts(model)
    lg.log(f"đóng băng {FROZEN_PARAM_BRANCHES}; BN running stats đông cứng {BN_FROZEN_BRANCHES}; "
           f"tổng tham số={total} trainable={trainable} frozen={frozen} "
           f"model.training={model.training} detail.training={model.detail.training} "
           f"segment.training={model.segment.training}")
    lg.log(f"tham số trainable theo nhánh: {per_branch}")

    opt = torch.optim.AdamW(build_param_groups(model, ec["lr_semantic"], ec["lr_head"]),
                            weight_decay=ec["weight_decay"])
    for g in opt.param_groups:
        lg.log(f"optimizer group name={g['name']} lr={g['lr']} n_tensors={len(g['params'])} "
               f"n_params={sum(p.numel() for p in g['params'])}")
    guard = VramGuard.from_config(cfg["runtime"], log=lg.log) if dev == "cuda" else None
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    if a.overfit_check:
        return run_overfit_check(model, opt, cfg, ec, lg, paths, guard, dev)

    losses, n_steps, steps_per_epoch = run_training(model, opt, cfg, ec, lg, paths, guard, dev,
                                                     max_steps=a.max_steps)
    mem = {}
    if dev == "cuda":
        mem = {"max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    out = lg.dir / ("model_partial.pt" if a.max_steps else "model_final.pt")
    torch.save(model.state_dict(), out)
    out_sha = sha256_file(out)
    lg.log(f"đã ghi {out} sha256={out_sha}; {mem}")
    lg.save_metrics({
        "checkpoint": paths["pretrained_ckpt"], "checkpoint_sha256": orig_sha, "head_mid_chan": hm,
        "init_ckpt": init_ckpt.relative_to(ROOT).as_posix(), "init_ckpt_sha256": init_sha,
        "frozen_param_branches": list(FROZEN_PARAM_BRANCHES), "bn_frozen_branches": list(BN_FROZEN_BRANCHES),
        "n_params_total": total, "n_params_trainable": trainable, "n_params_frozen": frozen,
        "n_trainable_per_branch": per_branch,
        "optimizer_groups": [{"name": g["name"], "lr": g["lr"],
                               "n_params": sum(p.numel() for p in g["params"])} for g in opt.param_groups],
        "lr_semantic": ec["lr_semantic"], "lr_head": ec["lr_head"],
        "epochs": ec["epochs"], "n_steps": n_steps, "steps_per_epoch": steps_per_epoch,
        "batch_size": ec["batch_size"], "partial_run": bool(a.max_steps), "max_steps": a.max_steps,
        "list": ec["list"], "aux_weight": ec["aux_weight"], "loss_last": losses[-1],
        "model_path": out.relative_to(ROOT).as_posix(), "model_sha256": out_sha, **mem,
    })


if __name__ == "__main__":
    main()
