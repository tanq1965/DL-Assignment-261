"""Tiêu chí C: overfit một batch (2 ảnh train, crop từ TrainTransform, lấy một lần rồi giữ nguyên).

Toàn bộ tham số được train; loss = CE(ignore) logits chính + 4 đầu phụ, trọng số aux_weight
(đơn giản hoá, không phải OHEM của repo gốc). Đạt nếu loss cuối <= loss_ratio_threshold x loss đầu.
Tham số lấy từ configs/overfit.yaml; seed/crop từ configs/base.yaml.
"""
import argparse
import random
import sys
import tempfile
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F

from _common import ROOT, load_config, setup_utf8, start_run, write_sample_list
from src.data.acdc_dataset import ACDCDataset
from src.engine.seed import set_seed
from src.engine.sysinfo import env_lines
from src.models.build import build_model, load_pretrained


def main():
    setup_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "overfit.yaml"))
    a = ap.parse_args()
    oc = load_config(a.config)
    base_path = ROOT / "configs" / "base.yaml"
    cfg = load_config(base_path)
    assert oc["optimizer"] == "AdamW", "chỉ hỗ trợ AdamW"
    seed, ign = cfg["seed"], cfg["ignore_label"]
    set_seed(seed)
    lg, paths = start_run("overfit_one_batch", a.config, seed, extra_configs=[base_path])
    for l in env_lines():
        lg.log(l)
    lg.log(f"cấu hình: {oc}")

    sample = ROOT / paths["data_sample_dir"]
    with tempfile.TemporaryDirectory() as td:
        lst = Path(td) / "sample.txt"
        rel = write_sample_list(sample, lst)
        ds = ACDCDataset(sample, lst, cfg["data"], "train", seed=seed, ignore_label=ign)
        idx = sorted(random.Random(seed).sample(range(len(ds)), oc["batch_size"]))
        lg.log("ảnh trong batch: " + ", ".join(Path(rel[i]).name for i in idx))
        items = [ds[i] for i in idx]  # lấy MỘT lần rồi giữ nguyên
        x = torch.stack([it[0] for it in items])
        y = torch.stack([it[1] for it in items])
    lg.log(f"batch: x={tuple(x.shape)} {x.dtype}, y={tuple(y.shape)} {y.dtype}")

    model = build_model(cfg["num_classes"], "train", cfg["model"]["head_mid_chan"])
    load_pretrained(model, ROOT / paths["pretrained_ckpt"], strict=True)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lg.log(f"tham số train: {n_train}")
    opt = torch.optim.AdamW(model.parameters(), lr=oc["lr"], weight_decay=oc["weight_decay"])
    proc = psutil.Process()
    losses, times = [], []
    steps = oc["steps"]
    for step in range(steps):
        t0 = time.perf_counter()
        outs = model(x)
        loss = F.cross_entropy(outs[0], y, ignore_index=ign)
        for o in outs[1:]:
            loss = loss + oc["aux_weight"] * F.cross_entropy(o, y, ignore_index=ign)
        losses.append(float(loss))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        times.append(time.perf_counter() - t0)
        if step + 1 == oc["timing_check_steps"]:
            est = sum(times) / len(times) * steps / 60
            lg.log(f"ước lượng {steps} bước: {est:.1f} phút (trung bình {sum(times)/len(times):.2f}s/bước)")
            if est > oc["max_minutes"]:
                lg.log(f"DỪNG: dự kiến {est:.1f} phút > {oc['max_minutes']} phút. Không tự giảm số bước.")
                lg.save_metrics({"stopped": True, "estimated_minutes": est})
                sys.exit(2)
        if step % oc["log_every"] == 0 or step == steps - 1:
            keep = y != ign
            acc = float((outs[0].argmax(1)[keep] == y[keep]).float().mean())
            lg.log(f"bước {step+1}/{steps} loss={losses[-1]:.4f} pixel_acc(train-mode)={acc:.4f} "
                   f"{times[-1]:.2f}s RSS={proc.memory_info().rss/2**30:.2f}GiB")
    first, last = losses[0], losses[-1]
    ratio = last / first
    passed = last <= oc["loss_ratio_threshold"] * first
    lg.log(f"loss đầu={first:.4f} loss cuối={last:.4f} tỉ lệ={ratio:.4f} "
           f"(ngưỡng {oc['loss_ratio_threshold']}) -> {'ĐẠT' if passed else 'KHÔNG ĐẠT'}")
    lg.log(f"(thông tin thêm) trung bình 10 bước cuối={sum(losses[-10:])/10:.4f}")
    lg.save_metrics({"loss_first": first, "loss_last": last, "ratio": ratio, "passed": passed,
                     "losses": losses, "sec_per_step_mean": sum(times) / len(times),
                     "peak_rss_gib_last": proc.memory_info().rss / 2**30, "steps": steps,
                     "batch_images": [Path(rel[i]).name for i in idx]})


if __name__ == "__main__":
    main()
