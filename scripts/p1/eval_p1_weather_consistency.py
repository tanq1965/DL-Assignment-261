"""Đánh giá method P (Person B, weather-aug + consistency) trên --dataset acdc_valid hoặc cityscapes_val.

Mã của B nằm trong các thư mục con `p1/` song song với mã của A (xem scripts/p1/train_p1_weather_consistency.py).

  python -X utf8 scripts/p1/eval_p1_weather_consistency.py --config configs/p1/eval_p1_acdc_valid.yaml \
      --dataset acdc_valid --model-ckpt runs/train_p1_weather_consistency_<timestamp>/model_final.pt
  python -X utf8 scripts/p1/eval_p1_weather_consistency.py --config configs/p1/eval_p1_cityscapes.yaml \
      --dataset cityscapes_val --model-ckpt runs/train_p1_weather_consistency_<timestamp>/model_final.pt

Wrapper RIÊNG của B (không sửa scripts/eval_model.py của A, xem docs/HANDOFF.md §4.5: eval_model.py hiện
chỉ nạp bn_stats, chưa nạp tham số huấn luyện). Cùng đường đánh giá và cùng khoá metrics.json như
eval_model.py (HANDOFF §3) để scripts/analyze_findings.py và công cụ của C dùng được không đổi: `checkpoint`/
`checkpoint_sha256` vẫn là checkpoint GỐC (dùng để khởi tạo trước khi train P, giữ cho đối chiếu provenance),
thêm `model_ckpt`/`model_ckpt_sha256` cho trọng số ĐÃ TRAIN của P được nạp để suy luận.

single-scale, không flip, batch 1, fp32, TF32 tắt, cudnn.benchmark=False (src/engine/runtime.py), eval_size
từ configs/base.yaml (native -> predict_labels(input_size=None)). Guard ACDC giữ nguyên MẶC ĐỊNH (không
allow_test). Cờ `--allow-test` (mặc định False, PHẢI truyền tay) chỉ dùng cho đánh giá cuối cùng, MỘT
LẦN, trên ACDC val chính thức (406 ảnh, `splits/acdc_val_official_406.txt` — KHÔNG PHẢI ACDC benchmark
test set 2.000 ảnh không nhãn công khai) — xem `configs/final/eval_official_acdc_val406.yaml`,
`docs/HANDOFF_FINAL_to_C.md`. Không dùng cờ này cho việc chọn cấu hình/checkpoint thường ngày.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/ (chứa _common.py)

from _common import ROOT, load_config, setup_utf8, start_run  # noqa: E402
from src.data.acdc_dataset import ACDCDataset, make_loader  # noqa: E402
from src.data.acdc_listing import CONDITIONS, parse_rgb  # noqa: E402
from src.data.cityscapes_val import CityscapesVal  # noqa: E402
from src.engine.metrics import ConfusionMatrix  # noqa: E402
from src.engine.predict import predict_labels, resolve_eval_size  # noqa: E402
from src.engine.runtime import VramGuard, require_device, setup_runtime, sha256_file  # noqa: E402
from src.engine.seed import set_seed  # noqa: E402
from src.engine.sysinfo import env_lines  # noqa: E402
from src.models.build import build_model, load_pretrained  # noqa: E402

CLASS_NAMES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
               "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
               "motorcycle", "bicycle"]


def load_trained_model(pretrained_ckpt, model_ckpt, n_classes, head_mid_chan):
    """Dựng ở aux_mode='train' (62 BN, như load_eval_model), nạp checkpoint gốc rồi ĐÈ bằng trọng số đã
    train của P (strict: cùng kiến trúc, không thêm/bớt tham số), rồi đặt aux_mode='eval' + .eval()."""
    net = build_model(n_classes, "train", head_mid_chan)
    load_pretrained(net, pretrained_ckpt, strict=True)
    sd = torch.load(model_ckpt, map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=True)
    net.aux_mode = "eval"
    net.eval()
    return net


def condition_counts(rgb_paths):
    cnt = {c: 0 for c in CONDITIONS}
    for p in rgb_paths:
        cnt[parse_rgb(p)["cond"]] += 1
    return cnt


def summarize_cm(cm):
    r = cm.compute()
    return {"miou": r["miou"], "iou": r["iou"], "n_classes_in_mean": r["n_classes_in_mean"], "pixel_acc": r["pixel_acc"]}


def run_acdc(ec, cfg, paths, lg, net, input_size, dev, model_ckpt_info, allow_test=False):
    root = paths[ec.get("root_key", "acdc_trainval_root")]
    lst = ROOT / ec["list"]
    ds = ACDCDataset(root, lst, cfg["data"], "eval", seed=cfg["seed"], ignore_label=cfg["ignore_label"],
                      allow_test=allow_test)
    listing = [l.strip() for l in lst.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert ds.rgb_paths == listing, "thứ tự ds.rgb_paths khác thứ tự dòng trong list"
    cnt = condition_counts(ds.rgb_paths)
    lg.log(f"{len(ds)} ảnh từ {ec['list']}; số ảnh mỗi điều kiện: {cnt}")
    if len(ds) != ec["expected_n_images"] or cnt != ec["expected_per_condition"]:
        lg.log(f"DỪNG: số ảnh {len(ds)} / theo điều kiện {cnt} khác kỳ vọng "
               f"{ec['expected_n_images']} / {ec['expected_per_condition']}")
        raise SystemExit(3)
    assert ec["batch_size"] == 1
    dl = make_loader(ds, 1, False, cfg["seed"], num_workers=cfg["data"]["num_workers"])
    n, ign = cfg["num_classes"], cfg["ignore_label"]
    cm = ConfusionMatrix(n, ign)
    cms = {c: ConfusionMatrix(n, ign) for c in CONDITIONS}
    guard = VramGuard.from_config(cfg["runtime"], log=lg.log) if dev == "cuda" else None
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_model, t0 = 0.0, time.perf_counter()
    for i, (x, y) in enumerate(dl):
        cond = parse_rgb(ds.rgb_paths[i])["cond"]
        x = x.to(dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        pred = predict_labels(net, x, y.shape[1:], cfg["data"], input_size)
        if dev == "cuda":
            torch.cuda.synchronize()
        t_model += time.perf_counter() - t1
        cm.update(pred, y)
        cms[cond].update(pred, y)
        if guard:
            guard.check(i + 1)
        if (i + 1) % ec["log_every"] == 0 or i + 1 == len(ds):
            lg.log(f"{i+1}/{len(ds)} mIoU(tạm)={cm.compute()['miou']*100:.2f} {time.perf_counter()-t0:.1f}s")
    total = time.perf_counter() - t0
    tot = summarize_cm(cm)
    per = {c: summarize_cm(cms[c]) for c in CONDITIONS}
    assert torch.equal(cm.mat, sum(cms[c].mat for c in CONDITIONS)), "ma trận tổng != tổng ma trận điều kiện"
    lg.log(f"mIoU chuẩn TỔNG ({len(ds)} ảnh)={tot['miou']*100:.2f} n_classes_in_mean={tot['n_classes_in_mean']} "
           f"pixel_acc={tot['pixel_acc']*100:.2f}")
    for c in CONDITIONS:
        lg.log(f"mIoU {c} ({cnt[c]} ảnh)={per[c]['miou']*100:.2f} n_classes_in_mean={per[c]['n_classes_in_mean']} "
               f"pixel_acc={per[c]['pixel_acc']*100:.2f}")
    mem = {}
    if dev == "cuda":
        mem = {"max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    lg.log(f"thời gian tổng={total:.1f}s; thời gian mô hình={t_model:.1f}s ({t_model/len(ds):.3f}s/ảnh); {mem}")
    lg.save_metrics({
        "dataset": "acdc_valid", "list": ec["list"], "n_images": len(ds), "n_per_condition": cnt,
        **model_ckpt_info,
        "eval_size": cfg["data"]["eval_size"],
        "miou": tot["miou"], "iou": dict(zip(CLASS_NAMES, tot["iou"])), "pixel_acc": tot["pixel_acc"],
        "n_classes_in_mean": tot["n_classes_in_mean"],
        "per_condition": {c: {"n_images": cnt[c], "miou": per[c]["miou"], "iou": dict(zip(CLASS_NAMES, per[c]["iou"])),
                              "pixel_acc": per[c]["pixel_acc"], "n_classes_in_mean": per[c]["n_classes_in_mean"],
                              "confusion_matrix": cms[c].mat.tolist()} for c in CONDITIONS},
        "total_sec": total, "model_sec": t_model, **mem,
        "confusion_matrix": cm.mat.tolist(), "runtime": cfg["runtime"], "verdict": None,
        "allow_test": allow_test,
    })


def run_cityscapes(ec, cfg, paths, lg, net, input_size, dev, model_ckpt_info):
    ds = CityscapesVal(paths["cityscapes_root"], ROOT / ec["list"], cfg["data"], cfg["ignore_label"])
    assert len(ds) == ec["expected_n_images"], f"{len(ds)} ảnh != {ec['expected_n_images']}"
    dl = make_loader(ds, ec["batch_size"], False, cfg["seed"], num_workers=cfg["data"]["num_workers"])
    cm = ConfusionMatrix(cfg["num_classes"], cfg["ignore_label"])
    guard = VramGuard.from_config(cfg["runtime"], log=lg.log) if dev == "cuda" else None
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_model, t0 = 0.0, time.perf_counter()
    for i, (x, y, _) in enumerate(dl, 1):
        x = x.to(dev)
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
    mem = {}
    if dev == "cuda":
        mem = {"max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    lg.log(f"mIoU chuẩn={res['miou']*100:.2f} pixel_acc={res['pixel_acc']*100:.2f} "
           f"n_classes_in_mean={res['n_classes_in_mean']}")
    lg.log(f"thời gian tổng={total:.1f}s; thời gian mô hình={t_model:.1f}s ({t_model/len(ds):.3f}s/ảnh); {mem}")
    lg.save_metrics({
        "dataset": "cityscapes_val", "n_images": len(ds), **model_ckpt_info,
        "eval_size": cfg["data"]["eval_size"],
        "miou": res["miou"], "iou": dict(zip(CLASS_NAMES, res["iou"])), "pixel_acc": res["pixel_acc"],
        "n_classes_in_mean": res["n_classes_in_mean"], "total_sec": total, "model_sec": t_model, **mem,
        "confusion_matrix": cm.mat.tolist(), "runtime": cfg["runtime"],
    })


def main():
    setup_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True, choices=["cityscapes_val", "acdc_valid"])
    ap.add_argument("--model-ckpt", required=True, help="trọng số ĐÃ TRAIN của P (model_final.pt)")
    ap.add_argument("--allow-test", action="store_true",
                    help="CHỈ dùng cho đánh giá cuối cùng trên ACDC val chính thức (406 ảnh, MỘT LẦN "
                         "duy nhất) — mặc định False, không dùng cho việc chọn cấu hình/checkpoint "
                         "thường ngày (xem docs/protocol.md, docs/HANDOFF_FINAL_to_C.md).")
    a = ap.parse_args()
    ec = load_config(a.config)
    assert ec["dataset"] == a.dataset, f"config dành cho {ec['dataset']}, không phải {a.dataset}"
    assert ec["batch_size"] == 1, "protocol.md §5: batch 1 khi eval cho mọi phương pháp"
    base_path = ROOT / "configs" / "base.yaml"
    cfg = load_config(base_path)
    set_seed(cfg["seed"])
    lg, paths = start_run(ec["name"], a.config, cfg["seed"], extra_configs=[base_path])
    for l in env_lines():
        lg.log(l)
    setup_runtime(cfg["runtime"]["deterministic"], log=lg.log)
    dev = require_device(ec["device"])

    pretrained_ckpt = ROOT / paths["pretrained_ckpt"]
    pretrained_sha = sha256_file(pretrained_ckpt)
    model_ckpt_sha = sha256_file(a.model_ckpt)
    lg.log(f"checkpoint gốc={paths['pretrained_ckpt']} sha256={pretrained_sha}")
    lg.log(f"model_ckpt (P, đã train)={a.model_ckpt} sha256={model_ckpt_sha}")
    hm = cfg["model"]["head_mid_chan"]
    net = load_trained_model(pretrained_ckpt, a.model_ckpt, cfg["num_classes"], hm).to(dev)
    lg.log(f"head_mid_chan={hm}; net.training={net.training} aux_mode={net.aux_mode}")
    input_size = resolve_eval_size(cfg["data"]["eval_size"])
    lg.log(f"eval_size={cfg['data']['eval_size']} -> input_size={input_size}")

    model_ckpt_info = {
        "checkpoint": paths["pretrained_ckpt"], "checkpoint_sha256": pretrained_sha, "head_mid_chan": hm,
        "model_ckpt": a.model_ckpt, "model_ckpt_sha256": model_ckpt_sha,
        "bn_stats": None, "bn_stats_sha256": None,
    }
    if a.allow_test:
        lg.log("CẢNH BÁO: --allow-test được truyền — đang nạp dữ liệu thuộc tập test (ACDC val chính "
               "thức). Chỉ hợp lệ cho đánh giá cuối cùng, một lần.")
    if a.dataset == "acdc_valid":
        return run_acdc(ec, cfg, paths, lg, net, input_size, dev, model_ckpt_info, allow_test=a.allow_test)
    return run_cityscapes(ec, cfg, paths, lg, net, input_size, dev, model_ckpt_info)


if __name__ == "__main__":
    main()
