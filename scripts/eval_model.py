"""Đánh giá mô hình gốc (B0) trên một tập: --dataset cityscapes_val (kiểm tra, có tiêu chí) hoặc
--dataset acdc_valid (phép đo theo điều kiện, KHÔNG có ngưỡng đạt/không đạt; chỉ ACDC valid của nhóm,
guard ACDC giữ nguyên, không allow_test).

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
from src.data.acdc_dataset import ACDCDataset
from src.data.acdc_listing import CONDITIONS, parse_rgb
from src.data.cityscapes_val import CityscapesVal
from src.engine import finetune as FT
from src.engine.adabn import load_bn_stats, sha256_file as _sha
from src.engine.measure import net_input_size
from src.engine.metrics import ConfusionMatrix
from src.engine.predict import predict_labels, resolve_eval_size
from src.engine.runtime import VramGuard, require_device, setup_runtime, sha256_file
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


def maybe_load_bn_stats(net, ec, lg):
    """Nếu config có model.bn_stats: nạp thống kê BN (AdaBN) vào net, trả (đường dẫn, sha256); không thì (None, None)
    và net giữ nguyên thống kê checkpoint (B0)."""
    rel = (ec.get("model") or {}).get("bn_stats")
    if not rel:
        return None, None
    path = ROOT / rel
    sha = _sha(path)
    load_bn_stats(net, path)
    lg.log(f"bn_stats={rel} sha256={sha} (đã nạp vào mọi BN, strict)")
    return rel, sha


def maybe_load_finetuned(net, ec, lg):
    """Nếu config có model.finetuned (file tham số B2/B3 đã huấn luyện, dạng {"method", "state", "meta"}): nạp bằng
    torch.load(weights_only=True), kiểm strict tập khoá theo phương pháp, chép vào net; trả dict cho
    metrics.json["model"]["finetuned_params"]. Không có khoá thì trả None (net giữ nguyên)."""
    rel = (ec.get("model") or {}).get("finetuned")
    if not rel:
        return None
    path = Path(rel)
    if not path.is_absolute():
        path = ROOT / rel
    obj = torch.load(path, map_location="cpu", weights_only=True)
    method = obj["method"]
    FT.load_finetuned(net, obj["state"], method)
    names = FT.expected_trainable_names(net, method)
    meta = obj.get("meta") or {}
    info = {"method": method, "n_params": int(sum(v.numel() for k, v in obj["state"].items() if k in names)),
            "path": str(rel), "sha256": _sha(path), "run_id": meta.get("run_id"), "epoch": meta.get("epoch")}
    lg.log(f"finetuned={rel} method={method} n_params={info['n_params']} sha256={info['sha256']} "
           f"run_id={info['run_id']} epoch={info['epoch']} (strict)")
    return info


def condition_counts(rgb_paths):
    cnt = {c: 0 for c in CONDITIONS}
    for p in rgb_paths:
        cnt[parse_rgb(p)["cond"]] += 1
    return cnt


def summarize_cm(cm):
    r = cm.compute()
    return {"miou": r["miou"], "iou": r["iou"], "n_classes_in_mean": r["n_classes_in_mean"], "pixel_acc": r["pixel_acc"]}


def evaluate_acdc_loop(net, ds, dl, cfg, input_size, dev, cm, cms, guard=None, log=None, log_every=50):
    """Vòng đánh giá ACDC dùng chung (eval_model.py và huấn luyện B2/B3): predict_labels native, cộng dồn ma trận tổng
    `cm` và ma trận từng điều kiện `cms` (điều kiện lấy từ ds.rgb_paths[i]). Không đổi chế độ train/eval của net
    (người gọi đặt net.eval()). Trả {"shapes", "net_shapes", "model_sec", "total_sec"}."""
    shapes, net_shapes, t_model = set(), set(), 0.0
    t0 = time.perf_counter()
    for i, (x, y) in enumerate(dl):
        cond = parse_rgb(ds.rgb_paths[i])["cond"]
        x = x.to(dev)
        shapes.add(tuple(x.shape[2:]))
        net_shapes.add(tuple(net_input_size(input_size, x.shape[2:], cfg['data']['eval_round_divisor'])))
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
        if log and ((i + 1) % log_every == 0 or i + 1 == len(ds)):
            log(f"{i+1}/{len(ds)} mIoU(tạm)={cm.compute()['miou']*100:.2f} {time.perf_counter()-t0:.1f}s")
    return {"shapes": shapes, "net_shapes": net_shapes, "model_sec": t_model, "total_sec": time.perf_counter() - t0}


def run_acdc(a, ec, cfg, paths, lg, net, input_size, dev, sha, hm, bn=(None, None), fin=None):
    """ACDC valid của nhóm (acdc_valid.txt), batch 1, không xáo trộn; điều kiện lấy từ ds.rgb_paths[i].
    Tích luỹ confusion matrix tổng và riêng từng điều kiện. Phép đo, không có ngưỡng."""
    root = paths["acdc_trainval_root"]
    lst = ROOT / ec["list"]
    ds = ACDCDataset(root, lst, cfg["data"], "eval", seed=cfg["seed"], ignore_label=cfg["ignore_label"])  # guard ACDC bật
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
    lg.log(f"num_workers={cfg['data']['num_workers']}; root={root}")
    n, ign = cfg["num_classes"], cfg["ignore_label"]
    cm = ConfusionMatrix(n, ign)
    cms = {c: ConfusionMatrix(n, ign) for c in CONDITIONS}
    guard = VramGuard.from_config(cfg["runtime"], log=lg.log) if dev == "cuda" else None
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    r = evaluate_acdc_loop(net, ds, dl, cfg, input_size, dev, cm, cms, guard=guard, log=lg.log, log_every=ec["log_every"])
    shapes, net_shapes, t_model, total = r["shapes"], r["net_shapes"], r["model_sec"], r["total_sec"]
    tot = summarize_cm(cm)
    per = {c: summarize_cm(cms[c]) for c in CONDITIONS}
    assert torch.equal(cm.mat, sum(cms[c].mat for c in CONDITIONS)), "ma trận tổng != tổng ma trận điều kiện"
    lg.log(f"kích thước ảnh vào: {sorted(shapes)}; kích thước vào mạng sau làm tròn bội {cfg['data']['eval_round_divisor']}: {sorted(net_shapes)}")
    lg.log(f"{'lớp':<14} {'tổng':>7} " + " ".join(f"{c:>7}" for c in CONDITIONS))

    def f(v):
        return "    nan" if v != v else f"{v*100:7.2f}"
    for k, name in enumerate(CLASS_NAMES):
        lg.log(f"{name:<14} {f(tot['iou'][k])} " + " ".join(f(per[c]["iou"][k]) for c in CONDITIONS))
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
    lg.log("PHÉP ĐO (không có ngưỡng đạt/không đạt). Lưu ý: night chỉ có một recording (phương sai).")
    lg.save_metrics({
        "dataset": a.dataset, "list": ec["list"], "n_images": len(ds), "n_per_condition": cnt,
        "checkpoint": paths["pretrained_ckpt"], "checkpoint_sha256": sha, "head_mid_chan": hm,
        "eval_size": cfg["data"]["eval_size"], "input_shapes": sorted(shapes), "net_input_shapes": sorted(net_shapes),
        "bn_stats": bn[0], "bn_stats_sha256": bn[1], "model": {"finetuned_params": fin},
        "miou": tot["miou"], "iou": dict(zip(CLASS_NAMES, tot["iou"])), "pixel_acc": tot["pixel_acc"],
        "n_classes_in_mean": tot["n_classes_in_mean"],
        "per_condition": {c: {"n_images": cnt[c], "miou": per[c]["miou"], "iou": dict(zip(CLASS_NAMES, per[c]["iou"])),
                              "pixel_acc": per[c]["pixel_acc"], "n_classes_in_mean": per[c]["n_classes_in_mean"],
                              "confusion_matrix": cms[c].mat.tolist()} for c in CONDITIONS},
        "total_sec": total, "model_sec": t_model, **mem,
        "confusion_matrix": cm.mat.tolist(), "runtime": cfg["runtime"], "verdict": None,
    })


def main():
    setup_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "eval_b0_cityscapes.yaml"))
    ap.add_argument("--dataset", required=True, choices=["cityscapes_val", "acdc_valid"])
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
    dev = require_device(ec["device"])

    ckpt = ROOT / paths["pretrained_ckpt"]
    sha = sha256_file(ckpt)
    lg.log(f"checkpoint={paths['pretrained_ckpt']} sha256={sha} size={ckpt.stat().st_size}")
    hm = cfg["model"]["head_mid_chan"]
    net = load_eval_model(ckpt, cfg["num_classes"], hm).to(dev)
    lg.log(f"head_mid_chan={hm}; net.training={net.training} aux_mode={net.aux_mode}")
    bn = maybe_load_bn_stats(net, ec, lg)
    fin = maybe_load_finetuned(net, ec, lg)
    input_size = resolve_eval_size(cfg["data"]["eval_size"])
    lg.log(f"eval_size={cfg['data']['eval_size']} -> input_size={input_size} (làm tròn bội {cfg['data']['eval_round_divisor']})")

    if a.dataset == "acdc_valid":
        return run_acdc(a, ec, cfg, paths, lg, net, input_size, dev, sha, hm, bn, fin)

    ds = CityscapesVal(paths["cityscapes_root"], ROOT / ec["list"], cfg["data"], cfg["ignore_label"])
    assert len(ds) == ec["expected_n_images"], f"{len(ds)} ảnh != {ec['expected_n_images']}"
    dl = make_loader(ds, ec["batch_size"], False, cfg["seed"], num_workers=cfg["data"]["num_workers"])
    lg.log(f"{len(ds)} ảnh từ {ec['list']}; num_workers={cfg['data']['num_workers']}")

    cm = ConfusionMatrix(cfg["num_classes"], cfg["ignore_label"])
    raw_hist = torch.zeros(256, dtype=torch.int64)
    guard = VramGuard.from_config(cfg["runtime"], log=lg.log) if dev == "cuda" else None
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    shapes, net_shapes, t_model = set(), set(), 0.0
    t0 = time.perf_counter()
    for i, (x, y, h) in enumerate(dl, 1):
        raw_hist += h.sum(0)
        x = x.to(dev)
        shapes.add(tuple(x.shape[2:]))
        net_shapes.add(tuple(net_input_size(input_size, x.shape[2:], cfg['data']['eval_round_divisor'])))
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
    lg.log(f"kích thước ảnh vào: {sorted(shapes)}; kích thước vào mạng sau làm tròn bội {cfg['data']['eval_round_divisor']}: {sorted(net_shapes)}")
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
        "head_mid_chan": hm, "eval_size": cfg["data"]["eval_size"], "input_shapes": sorted(shapes), "net_input_shapes": sorted(net_shapes),
        "bn_stats": bn[0], "bn_stats_sha256": bn[1], "model": {"finetuned_params": fin},
        "miou": res["miou"], "miou_plus1": m1, "iou": dict(zip(CLASS_NAMES, res["iou"])),
        "iou_plus1": dict(zip(CLASS_NAMES, ious1)), "pixel_acc": res["pixel_acc"],
        "n_classes_in_mean": res["n_classes_in_mean"], "reference_miou_plus1": ref,
        "diff_vs_reference": m1p - ref, "verdict": verdict, "raw_label_values": raw_vals,
        "raw_label_values_outside": extra, "total_sec": total, "model_sec": t_model, **mem,
        "confusion_matrix": cm.mat.tolist(), "runtime": cfg["runtime"],
    })


if __name__ == "__main__":
    main()
