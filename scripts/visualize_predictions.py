"""Tô màu dự đoán của model trên vài ảnh mẫu (định tính, khám phá nhanh — KHÔNG phải số liệu chính thức,
không dùng để chọn cấu hình hay báo cáo). Ghép ảnh gốc | nhãn thật | dự đoán, cùng bảng màu Cityscapes
(cityscapes_labels.labels_info) theo trainId.

python -X utf8 scripts/visualize_predictions.py [--source data_sample|acdc_valid] [--n-per-cond 3]
    [--bn-stats runs/bn_stats/b1_adabn_exact/bn_stats.pt] [--out runs/viz]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from _common import ROOT, load_config, sample_relpaths, setup_utf8
from src.data.acdc_dataset import ACDCDataset, make_loader
from src.data.acdc_listing import CONDITIONS, parse_rgb, read_listing
from src.data.cityscapes_labels import labels_info
from src.engine.adabn import load_bn_stats
from src.engine.config import load_paths
from src.engine.predict import predict_labels, resolve_eval_size
from src.engine.runtime import setup_runtime
from src.engine.seed import set_seed
from src.models.build import load_eval_model

PANEL_LABELS = ["anh goc", "nhan that", "du doan"]


def build_color_lut():
    """Bang 256 x 3 (uint8): trainId (0..18) -> mau Cityscapes chinh thuc; 255 (ignore) va moi gia tri
    khac -> den, giong tinh than CLASS_NAMES/colorize cua repo (không doi quy uoc nhan hien co)."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    for el in labels_info:
        tid = el["trainId"]
        if 0 <= tid < 19:
            lut[tid] = el["color"]
    return lut


def colorize(label_hw, lut):
    return lut[np.clip(label_hw, 0, 255)]


def pick_rel_paths(source, n_per_cond, root, splits_dir):
    if source == "data_sample":
        rel = sample_relpaths(root)
    else:
        rel = read_listing(splits_dir / "acdc_valid.txt")
    by_cond = {c: [] for c in CONDITIONS}
    for p in rel:
        by_cond[parse_rgb(p)["cond"]].append(p)
    out = []
    for c in CONDITIONS:
        out.extend(sorted(by_cond[c])[:n_per_cond])
    return out


def hstack_with_labels(panels, labels, pad=6, text_h=22):
    h = max(p.shape[0] for p in panels)
    canvas_rows = []
    for p, lb in zip(panels, labels):
        strip = np.full((text_h, p.shape[1], 3), 255, np.uint8)
        cv2.putText(strip, lb, (4, text_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        canvas_rows.append(np.concatenate([strip, p], axis=0))
    gap = np.full((canvas_rows[0].shape[0], pad, 3), 255, np.uint8)
    pieces = []
    for i, c in enumerate(canvas_rows):
        if i:
            pieces.append(gap)
        pieces.append(c)
    return np.concatenate(pieces, axis=1)


def main():
    setup_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["data_sample", "acdc_valid"], default="data_sample")
    ap.add_argument("--n-per-cond", type=int, default=3)
    ap.add_argument("--bn-stats", default=None, help="duong dan bn_stats.pt (B1); bo qua -> B0 (thong ke checkpoint)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = load_config(ROOT / "configs" / "base.yaml")
    paths = load_paths("local")
    set_seed(cfg["seed"])
    setup_runtime(cfg["runtime"]["deterministic"])
    dev = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"

    root = (ROOT / paths["data_sample_dir"]) if a.source == "data_sample" else Path(paths["acdc_trainval_root"])
    rel_paths = pick_rel_paths(a.source, a.n_per_cond, root, ROOT / "splits")
    tmp_list = ROOT / "runs" / "_viz_list.txt"
    tmp_list.parent.mkdir(parents=True, exist_ok=True)
    tmp_list.write_text("\n".join(rel_paths) + "\n", encoding="utf-8")

    ds = ACDCDataset(root, tmp_list, cfg["data"], mode="eval", ignore_label=cfg["ignore_label"])
    dl = make_loader(ds, 1, False, cfg["seed"], num_workers=0)

    hm = cfg["model"]["head_mid_chan"]
    net = load_eval_model(ROOT / paths["pretrained_ckpt"], cfg["num_classes"], hm).to(dev)
    tag = "b0"
    if a.bn_stats:
        load_bn_stats(net, ROOT / a.bn_stats)
        tag = "b1"
    input_size = resolve_eval_size(cfg["data"]["eval_size"])

    out_dir = Path(a.out) if a.out else ROOT / "runs" / "viz" / f"{a.source}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    lut = build_color_lut()

    sheet_rows = []
    for i, (x, y) in enumerate(dl):
        rel = rel_paths[i]
        cond = parse_rgb(rel)["cond"]
        stem = Path(rel).stem.replace("_rgb_anon", "")
        im_bgr = cv2.imdecode(np.fromfile(str(root / rel), dtype=np.uint8), cv2.IMREAD_COLOR)
        pred = predict_labels(net, x.to(dev), y.shape[1:], cfg["data"], input_size)[0].cpu().numpy()
        gt = y[0].numpy()

        h, w = im_bgr.shape[:2]
        scale = 480 / w
        small = cv2.resize(im_bgr, (480, int(h * scale)), interpolation=cv2.INTER_AREA)
        gt_small = cv2.resize(colorize(gt, lut), (480, int(h * scale)), interpolation=cv2.INTER_NEAREST)[:, :, ::-1]
        pred_small = cv2.resize(colorize(pred, lut), (480, int(h * scale)), interpolation=cv2.INTER_NEAREST)[:, :, ::-1]

        row = hstack_with_labels([small, gt_small, pred_small], PANEL_LABELS)
        cv2.imwrite(str(out_dir / f"{cond}_{stem}.png"), row)
        sheet_rows.append(row)
        print(f"{cond}_{stem}.png")

    sheet = np.concatenate(sheet_rows, axis=0)
    cv2.imwrite(str(out_dir / "_contact_sheet.png"), sheet)
    print(f"-> {out_dir} ({len(sheet_rows)} anh, tag={tag}, contact sheet: _contact_sheet.png)")


if __name__ == "__main__":
    main()
