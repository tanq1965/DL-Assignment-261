"""Train method P4a (Person B), Stage 3: tiếp tục fine-tune trên ACDC train (1198 ảnh, có nhãn thật,
splits/acdc_train.txt), CE(main+aux) trên 1 view, KHÔNG weather augmentation, KHÔNG consistency loss.

P4a = Sequential Synthetic-to-Real Domain Adaptation (curriculum learning): Stage 2 fine-tune trên
Cityscapes train + RandomWeather (= chạy configs/p3/train_p3a_weather_noconsistency.yaml, không có code
riêng — xem docs/P4A_PLAN.md), rồi Stage 3 (script này) tiếp tục fine-tune checkpoint TỐT NHẤT của Stage 2
trên ACDC train thật, không augmentation thêm. Stage 3 giống hệt scripts/p1/train_p1c_finetune_plain.py
(cùng dataset ACDCDataset(mode="train"), cùng freeze_backbone, cùng hyperparameter mặc định) và khác
ĐÚNG MỘT điểm: checkpoint khởi tạo là ec["init_ckpt"] (output đã chọn của Stage 2) thay vì
paths["pretrained_ckpt"] (checkpoint B0 gốc). sha256 của CẢ HAI được ghi lại để đối chiếu provenance.

  python -X utf8 scripts/p4/train_p4a_stage3_acdc_finetune.py \
      --config configs/p4/train_p4a_stage3_acdc_finetune.yaml --overfit-check
  python -X utf8 scripts/p4/train_p4a_stage3_acdc_finetune.py \
      --config configs/p4/train_p4a_stage3_acdc_finetune.yaml --max-steps 30
  python -X utf8 scripts/p4/train_p4a_stage3_acdc_finetune.py \
      --config configs/p4/train_p4a_stage3_acdc_finetune.yaml

Tái dùng tối đa: ACDCDataset(mode="train") của A, freeze_backbone/n_trainable của
scripts/p1/train_p1_weather_consistency.py, ce_main_plus_aux của src/engine/p1/losses.py — không chép
lại logic, import trực tiếp (giống train_p1c_finetune_plain.py). Eval dùng
scripts/p1/eval_p1_weather_consistency.py --model-ckpt <checkpoint của script này> (checkpoint-agnostic,
không cần script eval riêng).

KHÔNG sửa file chung (src/data/acdc_dataset.py, src/data/transforms.py, scripts/eval_model.py, splits/,
scripts/p1/train_p1c_finetune_plain.py, configs/p1/*, configs/p3/*, runs/ của các phương pháp trước).
"""
import argparse
import random
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                    # scripts/ (chứa _common.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p1"))             # scripts/p1/ (tái dùng freeze_backbone)

from _common import ROOT, load_config, setup_utf8, start_run, write_sample_list  # noqa: E402
from train_p1_weather_consistency import FROZEN_BRANCHES, freeze_backbone, n_trainable  # noqa: E402
from src.data.acdc_dataset import ACDCDataset, make_loader  # noqa: E402
from src.engine.p1.losses import ce_main_plus_aux  # noqa: E402
from src.engine.runtime import VramGuard, require_device, setup_runtime, sha256_file  # noqa: E402
from src.engine.seed import set_seed  # noqa: E402
from src.engine.sysinfo import env_lines  # noqa: E402
from src.models.build import build_model, load_pretrained  # noqa: E402


def resolve_init_ckpt(ec):
    raw = ec["init_ckpt"]
    if raw == "CHUA_CHON":
        raise SystemExit(
            "DỪNG: configs/p4/train_p4a_stage3_acdc_finetune.yaml có init_ckpt=CHUA_CHON. "
            "Chạy Stage 2 (configs/p3/train_p3a_weather_noconsistency.yaml) rồi chọn checkpoint tốt "
            "nhất bằng scripts/p4/select_best_stage2_checkpoint.py, điền đường dẫn vào init_ckpt.")
    p = ROOT / raw
    if not p.is_file():
        raise SystemExit(f"DỪNG: init_ckpt không tồn tại: {p}")
    return p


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
    ap.add_argument("--config", default=str(ROOT / "configs" / "p4" / "train_p4a_stage3_acdc_finetune.yaml"))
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
    lg.log(f"init_ckpt Stage 2 (P4a, ĐƯỢC nạp)={init_ckpt.relative_to(ROOT).as_posix()} sha256={init_sha}")
    hm = cfg["model"]["head_mid_chan"]
    model = build_model(cfg["num_classes"], "train", hm)
    load_pretrained(model, init_ckpt, strict=True)
    model.to(dev)
    freeze_backbone(model)
    lg.log(f"đóng băng {FROZEN_BRANCHES}; tham số train={n_trainable(model)}; model.training={model.training} "
           f"detail.training={model.detail.training} segment.training={model.segment.training}")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=ec["lr"], weight_decay=ec["weight_decay"])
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
        "frozen_branches": list(FROZEN_BRANCHES), "n_trainable": n_trainable(model),
        "epochs": ec["epochs"], "n_steps": n_steps, "steps_per_epoch": steps_per_epoch,
        "batch_size": ec["batch_size"], "partial_run": bool(a.max_steps), "max_steps": a.max_steps,
        "list": ec["list"], "aux_weight": ec["aux_weight"], "loss_last": losses[-1],
        "model_path": out.relative_to(ROOT).as_posix(), "model_sha256": out_sha, **mem,
    })


if __name__ == "__main__":
    main()
