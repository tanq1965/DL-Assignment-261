"""Đánh giá mô hình gốc (B0) trên một tập. Hiện chỉ hỗ trợ --dataset cityscapes_val.

single-scale, không flip, batch 1, fp32, TF32 tắt, cudnn.benchmark=False (src/engine/runtime.py),
eval_size từ configs/base.yaml (native -> predict_labels(input_size=None)). Cộng dồn ConfusionMatrix
(IoU chuẩn TP/(TP+FP+FN), số chính thức của nhóm). Thêm biến thể "+1" như repo gốc (evaluate.py:93:
tps/(tps+fps+fns+1), mean trên mọi lớp) CHỈ để so với README. Ghi sha256 checkpoint.
"""
import argparse
import time
from pathlib import Path

import torch

from _common import ROOT, load_config, setup_utf8, start_run
from src.data.acdc_dataset import make_loader
from src.data.cityscapes_val import CityscapesVal
from src.engine.metrics import ConfusionMatrix
from src.engine.predict import predict_labels, resolve_eval_size
from src.engine.runtime import VramGuard, setup_runtime, sha256_file
from src.engine.seed import set_seed
from src.engine.sysinfo import env_lines
from src.models.build import load_eval_model

CLASS_NAMES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
               "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
               "motorcycle", "bicycle"]


def iou_plus1(mat):
    """Như third_party_ref/evaluate.py:89-94: ious = tp/(tp+fp+fn+1); miou = nanmean (không có nan -> mean mọi lớp)."""
    m = mat.double()
    tp = m.diag()
    fp = m.sum(0) - tp
    fn = m.sum(1) - tp
    ious = tp / (tp + fp + fn + 1)
    return float(ious.nanmean()), [float(x) for x in ious]


def judge(value, crit):
    lo, hi = crit["pass"]
    rlo, rhi = crit["review"]
    if lo <= value <= hi:
        return "ĐẠT"
    if rlo <= value <= rhi:
        return "CẦN XEM LẠI"
    return "KHÔNG ĐẠT"


def main():
    setup_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "eval_b0_cityscapes.yaml"))
    ap.add_argument("--dataset", required=True, choices=["cityscapes_val"])
    a = ap.parse_args()
    ec = load_config(a.config)
    assert ec["dataset"] == a.dataset, f"config dành cho {ec['dataset']}, không phải {a.dataset}"
    assert ec["batch_size"] == 1 and ec["dtype"] == "fp32"
    base_path = ROOT / "configs" / "base.yaml"
    cfg = load_config(base_path)
    set_seed(cfg["seed"])
    lg, paths = start_run(ec["name"], a.config, cfg["seed"], extra_configs=[base_path])
    for l in env_lines():
        lg.log(l)
    setup_runtime(cfg["runtime"]["deterministic"], log=lg.log)
    dev = ec["device"]
    assert dev != "cuda" or torch.cuda.is_available(), "CUDA không có"

    ckpt = ROOT / paths["pretrained_ckpt"]
    sha = sha256_file(ckpt)
    lg.log(f"checkpoint={paths['pretrained_ckpt']} sha256={sha} size={ckpt.stat().st_size}")
    hm = cfg["model"]["head_mid_chan"]
    net = load_eval_model(ckpt, cfg["num_classes"], hm).to(dev)
    lg.log(f"head_mid_chan={hm}; net.training={net.training} aux_mode={net.aux_mode}")
    input_size = resolve_eval_size(cfg["data"]["eval_size"])
    lg.log(f"eval_size={cfg['data']['eval_size']} -> input_size={input_size} (làm tròn bội {cfg['data']['eval_round_divisor']})")

    ds = CityscapesVal(paths["cityscapes_root"], ROOT / ec["list"], cfg["data"], cfg["ignore_label"])
    assert len(ds) == ec["expected_n_images"], f"{len(ds)} ảnh != {ec['expected_n_images']}"
    dl = make_loader(ds, ec["batch_size"], False, cfg["seed"], num_workers=cfg["data"]["num_workers"])
    lg.log(f"{len(ds)} ảnh từ {ec['list']}; num_workers={cfg['data']['num_workers']}")

    cm = ConfusionMatrix(cfg["num_classes"], cfg["ignore_label"])
    raw_hist = torch.zeros(256, dtype=torch.int64)
    guard = VramGuard.from_config(cfg["runtime"], log=lg.log) if dev == "cuda" else None
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    shapes, t_model = set(), 0.0
    t0 = time.perf_counter()
    for i, (x, y, h) in enumerate(dl, 1):
        raw_hist += h.sum(0)
        x = x.to(dev)
        shapes.add(tuple(x.shape[2:]))
        if dev == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        pred = predict_labels(net, x, y.shape[1:], cfg["data"], input_size)
        if dev == "cuda":
            torch.cuda.synchronize()
        t_model += time.perf_counter() - t1
        cm.update(pred, y)
        if guard:
            guard.check(i)
        if i % ec["log_every"] == 0 or i == len(ds):
            lg.log(f"{i}/{len(ds)} mIoU(tạm)={cm.compute()['miou']*100:.2f} {time.perf_counter()-t0:.1f}s")
    total = time.perf_counter() - t0

    res = cm.compute()
    m1, ious1 = iou_plus1(cm.mat)
    m1p, mp = m1 * 100, res["miou"] * 100
    raw_vals = [v for v in range(256) if raw_hist[v] > 0]
    extra = [v for v in raw_vals if v > ec["expected_raw_label_values_max"]]
    lg.log(f"giá trị nhãn thô (trước ánh xạ) trên {len(ds)} nhãn: {raw_vals}")
    if extra:
        lg.log(f"CẦN HỎI: có giá trị nhãn thô ngoài 0..{ec['expected_raw_label_values_max']}: {extra}")
    lg.log(f"kích thước ảnh vào: {sorted(shapes)}")
    lg.log(f"{'lớp':<14} {'IoU':>7} {'IoU+1':>7}")
    for n, a_, b_ in zip(CLASS_NAMES, res["iou"], ious1):
        lg.log(f"{n:<14} {a_*100:7.2f} {b_*100:7.2f}")
    crit, ref = ec["criterion"], ec["reference"]["miou_plus1"]
    verdict = judge(m1p, crit)
    mem = {}
    if dev == "cuda":
        mem = {"max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    lg.log(f"mIoU chuẩn={mp:.2f}  mIoU+1={m1p:.2f}  (tham chiếu {ref}, chênh {m1p-ref:+.2f})  "
           f"pixel_acc={res['pixel_acc']*100:.2f}  n_classes_in_mean={res['n_classes_in_mean']}")
    lg.log(f"thời gian tổng={total:.1f}s; thời gian mô hình={t_model:.1f}s ({t_model/len(ds):.3f}s/ảnh); {mem}")
    lg.log(f"TIÊU CHÍ GHI TRƯỚC: mIoU+1={m1p:.2f} pass={crit['pass']} review={crit['review']} -> {verdict}")
    lg.save_metrics({
        "dataset": a.dataset, "n_images": len(ds), "checkpoint": paths["pretrained_ckpt"], "checkpoint_sha256": sha,
        "head_mid_chan": hm, "eval_size": cfg["data"]["eval_size"], "input_shapes": sorted(shapes),
        "miou": res["miou"], "miou_plus1": m1, "iou": dict(zip(CLASS_NAMES, res["iou"])),
        "iou_plus1": dict(zip(CLASS_NAMES, ious1)), "pixel_acc": res["pixel_acc"],
        "n_classes_in_mean": res["n_classes_in_mean"], "reference_miou_plus1": ref,
        "diff_vs_reference": m1p - ref, "verdict": verdict, "raw_label_values": raw_vals,
        "raw_label_values_outside": extra, "total_sec": total, "model_sec": t_model, **mem,
        "confusion_matrix": cm.mat.tolist(), "runtime": cfg["runtime"],
    })


if __name__ == "__main__":
    main()
