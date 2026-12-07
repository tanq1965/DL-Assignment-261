"""Train method P6 (HyperUL — Hyperbolic Uncertainty Loss, phỏng theo Chen et al. "Hyperbolic
Uncertainty Aware Semantic Segmentation", IEEE T-ITS 2023/2024 (DOI 10.1109/TITS.2023.3312290) — test
trực tiếp trên BiSeNetV2+ACDC trong paper gốc, refer/nbnfioulu-202311303447.pdf, xem docs/P6_PLAN.md).

REVISED 2026-12-07: P6 = P5 + HyperUL (KHÔNG PHẢI P4a + HyperUL như thiết kế ban đầu). MỞ RỘNG P5
(scripts/p5/train_p5_semantic_unfreeze.py) đúng MỘT điểm: thay CE(đầu chính) bằng HyperUL(đầu chính) —
src/engine/p6/losses.py:hyperul_main_plus_aux; đầu phụ vẫn CE thường. Mọi thứ khác GIỐNG HỆT P5: cùng
init_ckpt (= P3a epoch10, KHÔNG PHẢI checkpoint P5/P4a cuối cùng), cùng chiến lược đóng băng (Detail
Branch đóng băng, Semantic Branch HOÀN TOÀN trainable, BN running stats đông cứng ở CẢ HAI nhánh
backbone — KHÁC P4a, GIỐNG P5), cùng 2 param group optimizer (lr_semantic=1e-5, lr_head=1e-4), cùng
batch_size/epochs/aux_weight/save_every_epochs/seed. Lý do đổi baseline từ P4a sang P5: P5 (Semantic
Branch mở trainable) đã thắng P4a trên MỌI trục đo được (docs/HANDOFF_P5_to_C.md) nên P6 nên kiểm tra
"HyperUL có cải thiện thêm trên NỀN TỐT NHẤT hiện có (P5) không", chứ không phải trên nền đã bị P5 vượt.
So sánh có kiểm soát (controlled comparison) chính của P6 là với P5-20 (cùng 20 epoch) — P5-40 (chạy
thêm, không cùng training budget) chỉ dùng làm tham chiếu, KHÔNG dùng để kết luận "do loss" vs "do train
lâu hơn".

  python -X utf8 scripts/p6/train_p6_hyperul.py \
      --config configs/p6/train_p6_hyperul.yaml --overfit-check
  python -X utf8 scripts/p6/train_p6_hyperul.py \
      --config configs/p6/train_p6_hyperul.yaml --max-steps 30
  python -X utf8 scripts/p6/train_p6_hyperul.py \
      --config configs/p6/train_p6_hyperul.yaml

Tái dùng tối đa: freeze_for_p5/re_freeze_bn/build_param_groups/trainable_param_counts/param_counts/
FROZEN_PARAM_BRANCHES/TRAINABLE_BRANCHES/BN_FROZEN_BRANCHES của
scripts/p5/train_p5_semantic_unfreeze.py (KHÔNG viết lại — P6 cô lập đúng biến "hàm loss", tái dùng toàn
bộ chiến lược đóng băng/optimizer của P5), ACDCDataset/make_loader của A, VramGuard/require_device/
setup_runtime/sha256_file của src/engine/runtime.py. Eval dùng
scripts/p1/eval_p1_weather_consistency.py --model-ckpt <checkpoint của script này> (checkpoint-agnostic,
không cần script eval riêng).

KHÔNG sửa file chung (src/data/acdc_dataset.py, src/data/transforms.py, scripts/eval_model.py, splits/,
scripts/p1/*, scripts/p4/*, scripts/p5/*, configs/p1/*, configs/p3/*, configs/p4/*, configs/p5/*,
runs/ của các phương pháp trước).
"""
import argparse
import random
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                    # scripts/ (chứa _common.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p5"))             # scripts/p5/ (tái dùng freeze_for_p5)

from _common import ROOT, load_config, setup_utf8, start_run, write_sample_list  # noqa: E402
from train_p5_semantic_unfreeze import (  # noqa: E402
    BN_FROZEN_BRANCHES, FROZEN_PARAM_BRANCHES, TRAINABLE_BRANCHES,
    build_param_groups, freeze_for_p5, param_counts, trainable_param_counts,
)
from src.data.acdc_dataset import ACDCDataset, make_loader  # noqa: E402
from src.engine.p6.losses import hyperul_main_plus_aux  # noqa: E402
from src.engine.runtime import VramGuard, require_device, setup_runtime, sha256_file  # noqa: E402
from src.engine.seed import set_seed  # noqa: E402
from src.engine.sysinfo import env_lines  # noqa: E402
from src.models.build import build_model, load_pretrained  # noqa: E402

P5_CONFIG_PATH = ROOT / "configs" / "p5" / "train_p5_semantic_unfreeze.yaml"


def resolve_init_ckpt(ec):
    raw = ec["init_ckpt"]
    if raw == "CHUA_CHON":
        raise SystemExit(
            "DỪNG: configs/p6/train_p6_hyperul.yaml có init_ckpt=CHUA_CHON. init_ckpt của P6 PHẢI là "
            f"đúng checkpoint Stage 2 (P3a) mà P5 dùng — xem init_ckpt trong "
            f"{P5_CONFIG_PATH.relative_to(ROOT).as_posix()}.")
    p = ROOT / raw
    if not p.is_file():
        raise SystemExit(f"DỪNG: init_ckpt không tồn tại: {p}")
    return p


def verify_init_ckpt_matches_p5(init_ckpt, init_sha, log):
    """P6 PHẢI khởi tạo từ ĐÚNG checkpoint Stage 2 (P3a) mà P5 dùng, KHÔNG PHẢI checkpoint P5/P4a cuối
    cùng (cô lập đúng biến "hàm loss" trên NỀN P5, giống cách P5 từng cô lập biến "chiến lược đóng băng"
    trên nền P4a). Đối chiếu sha256 với init_ckpt khai trong config P5 lúc chạy, DỪNG nếu lệch -> không
    phụ thuộc comment tĩnh trong YAML có thể lỗi thời."""
    if not P5_CONFIG_PATH.is_file():
        log(f"CẢNH BÁO: không thấy {P5_CONFIG_PATH} để đối chiếu init_ckpt, bỏ qua kiểm tra chéo.")
        return
    p5_ec = load_config(P5_CONFIG_PATH)
    p5_raw = p5_ec.get("init_ckpt")
    if p5_raw in (None, "CHUA_CHON"):
        log(f"CẢNH BÁO: {P5_CONFIG_PATH} chưa điền init_ckpt, bỏ qua kiểm tra chéo.")
        return
    p5_ckpt = ROOT / p5_raw
    if not p5_ckpt.is_file():
        log(f"CẢNH BÁO: init_ckpt của P5 không tồn tại ({p5_ckpt}), bỏ qua kiểm tra chéo.")
        return
    p5_sha = sha256_file(p5_ckpt)
    if p5_sha != init_sha:
        raise SystemExit(
            "DỪNG: init_ckpt của P6 KHÁC init_ckpt Stage 2 của P5 "
            f"(P6 sha256={init_sha}, P5 sha256={p5_sha}, P5 init_ckpt={p5_raw}). "
            "P6 phải khởi tạo từ ĐÚNG checkpoint Stage 2 (P3a), không phải checkpoint khác (KHÔNG PHẢI "
            "checkpoint P5 đã train).")
    log(f"đối chiếu init_ckpt với P5 ({p5_raw}): sha256 KHỚP ({p5_sha})")


def step_loss(model, x, y, ign, aux_weight, t, h_r):
    outs = model(x)
    return hyperul_main_plus_aux(outs, y, ign, aux_weight, t, h_r)


def run_overfit_check(model, opt, cfg, ec, lg, paths, guard, dev):
    sample = ROOT / paths["data_sample_dir"]
    if not sample.exists():
        raise SystemExit(f"DỪNG: thiếu {sample} (cần cho --overfit-check)")
    oc = ec["overfit_check"]
    hu = ec["hyperul"]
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
        loss = step_loss(model, x, y, ign, aux_w, hu["t"], hu["h_r"])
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
    hu = ec["hyperul"]
    save_every = ec.get("save_every_epochs", 0)
    losses, step = [], 0
    t0 = time.perf_counter()
    stopped_early = False
    for epoch in range(1, ec["epochs"] + 1):
        epoch_losses = []
        for x, y in loader:
            step += 1
            x, y = x.to(dev), y.to(dev)
            loss = step_loss(model, x, y, ign, aux_w, hu["t"], hu["h_r"])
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
    ap.add_argument("--config", default=str(ROOT / "configs" / "p6" / "train_p6_hyperul.yaml"))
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

    hu = ec["hyperul"]
    lg.log(f"HyperUL: t={hu['t']} h_r={hu['h_r']} (c={hu.get('c')} KHÔNG dùng trong code, xem "
           f"src/engine/p6/losses.py)")

    orig_ckpt = ROOT / paths["pretrained_ckpt"]
    orig_sha = sha256_file(orig_ckpt)
    init_sha = sha256_file(init_ckpt)
    lg.log(f"checkpoint B0 gốc (chỉ để đối chiếu, KHÔNG nạp)={paths['pretrained_ckpt']} sha256={orig_sha}")
    lg.log(f"init_ckpt Stage 2 (P6, ĐƯỢC nạp)={init_ckpt.relative_to(ROOT).as_posix()} sha256={init_sha}")
    verify_init_ckpt_matches_p5(init_ckpt, init_sha, lg.log)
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
        "hyperul_t": hu["t"], "hyperul_h_r": hu["h_r"],
        "epochs": ec["epochs"], "n_steps": n_steps, "steps_per_epoch": steps_per_epoch,
        "batch_size": ec["batch_size"], "partial_run": bool(a.max_steps), "max_steps": a.max_steps,
        "list": ec["list"], "aux_weight": ec["aux_weight"], "loss_last": losses[-1],
        "model_path": out.relative_to(ROOT).as_posix(), "model_sha256": out_sha, **mem,
    })


if __name__ == "__main__":
    main()
