"""Phân tích hỗ trợ (post-hoc, chẩn đoán trên validation; KHÔNG thay chỉ số chính).

Đọc 5 ma trận nhầm lẫn (tổng + 4 điều kiện, hàng = nhãn thật, cột = dự đoán) trong metrics.json của một lần
eval và xuất bảng 19 lớp x (tổng, fog, night, rain, snow): số điểm ảnh nhãn thật, % trong điều kiện, FP, IoU.
Lớp có nhãn thật = 0 được đánh dấu. Thêm mIoU chỉ trên lớp có nhãn thật > 0 (post-hoc). Không chạy mô hình, không đọc ảnh.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

COLS = ["total", "fog", "night", "rain", "snow"]
CLASS_NAMES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
               "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
               "motorcycle", "bicycle"]


def analyze(mats):
    """mats: {col: ndarray[19,19] int64}. Trả về {col: dict(support, pct, fp, fn, tp, iou, miou_all, miou_support, ...)}."""
    out = {}
    for c, m in mats.items():
        m = np.asarray(m, dtype=np.int64)
        tp = np.diag(m)
        support = m.sum(axis=1)
        fp = m.sum(axis=0) - tp
        fn = support - tp
        denom = tp + fp + fn
        iou = np.full(len(tp), np.nan)
        ok = denom > 0
        iou[ok] = tp[ok] / denom[ok]
        has = support > 0
        out[c] = {
            "support": support.tolist(), "pct": (100.0 * support / support.sum()).tolist() if support.sum() else [0.0] * len(tp),
            "fp": fp.tolist(), "fn": fn.tolist(), "tp": tp.tolist(), "iou": iou.tolist(),
            "total_labeled_pixels": int(support.sum()),
            "miou_all": float(np.nanmean(iou)) if ok.any() else float("nan"),
            "n_classes_in_mean": int(ok.sum()),
            "miou_support_only": float(np.nanmean(iou[has])) if has.any() else float("nan"),
            "n_classes_support": int(has.sum()),
            "classes_zero_support": [i for i in range(len(tp)) if not has[i]],
        }
    return out


def load_mats(metrics):
    mats = {"total": np.array(metrics["confusion_matrix"], dtype=np.int64)}
    for c in COLS[1:]:
        mats[c] = np.array(metrics["per_condition"][c]["confusion_matrix"], dtype=np.int64)
    return mats


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _fmt(v, pct=False):
    if v != v:
        return "nan"
    return f"{v*100:.2f}" if pct else f"{v:.2f}"


def to_markdown(res, src, sha):
    L = [f"# Phân tích hỗ trợ B0 (post-hoc)", "",
         "**Post-hoc, chẩn đoán trên validation (acdc_valid). KHÔNG thay chỉ số chính.** Không diễn giải nguyên nhân.", "",
         f"Nguồn: `{src}` (sha256 `{sha}`). Hàng = nhãn thật, cột = dự đoán; điểm ảnh ignore (255) không có trong ma trận.", "",
         "## Số điểm ảnh có nhãn (tổng hàng) và tỉ lệ % trong điều kiện", "",
         "| Lớp | " + " | ".join(f"{c} (px)" for c in COLS) + " | " + " | ".join(f"{c} (%)" for c in COLS) + " |",
         "|---|" + "---:|" * (2 * len(COLS))]
    for k, n in enumerate(CLASS_NAMES):
        flag = " ⚠" if any(res[c]["support"][k] == 0 for c in COLS) else ""
        L.append(f"| {n}{flag} | " + " | ".join(f"{res[c]['support'][k]:,}" for c in COLS) + " | "
                 + " | ".join(f"{res[c]['pct'][k]:.3f}" for c in COLS) + " |")
    L += ["", "⚠ = lớp có nhãn thật = 0 trong ít nhất một cột.", "", "## FP (điểm ảnh dự đoán lớp này nhưng nhãn thật là lớp khác)", "",
          "| Lớp | " + " | ".join(COLS) + " |", "|---|" + "---:|" * len(COLS)]
    for k, n in enumerate(CLASS_NAMES):
        L.append(f"| {n} | " + " | ".join(f"{res[c]['fp'][k]:,}" for c in COLS) + " |")
    L += ["", "## IoU (%) (nan = lớp không có nhãn thật lẫn dự đoán)", "", "| Lớp | " + " | ".join(COLS) + " |",
          "|---|" + "---:|" * len(COLS)]
    for k, n in enumerate(CLASS_NAMES):
        cells = []
        for c in COLS:
            cell = _fmt(res[c]["iou"][k], True)
            if res[c]["support"][k] == 0:
                cell += " ⚠(support=0)"
            cells.append(cell)
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L += ["", "## mIoU (%)", "", "| Chỉ số | " + " | ".join(COLS) + " |", "|---|" + "---:|" * len(COLS),
          "| mIoU chuẩn (TP+FP+FN>0), như metrics.json | " + " | ".join(_fmt(res[c]["miou_all"], True) for c in COLS) + " |",
          "| n_classes_in_mean | " + " | ".join(str(res[c]["n_classes_in_mean"]) for c in COLS) + " |",
          "| **post-hoc** mIoU chỉ lớp có nhãn thật > 0 | " + " | ".join(_fmt(res[c]["miou_support_only"], True) for c in COLS) + " |",
          "| số lớp có nhãn thật > 0 | " + " | ".join(str(res[c]["n_classes_support"]) for c in COLS) + " |",
          "| điểm ảnh có nhãn | " + " | ".join(f"{res[c]['total_labeled_pixels']:,}" for c in COLS) + " |",
          "| lớp có nhãn thật = 0 | " + " | ".join(", ".join(CLASS_NAMES[i] for i in res[c]["classes_zero_support"]) or "-" for c in COLS) + " |", ""]
    return "\n".join(L)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--name", default="analysis_b0_acdc_valid")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = ap.parse_args()
    src = Path(a.metrics)
    metrics = json.loads(src.read_text(encoding="utf-8"))
    res = analyze(load_mats(metrics))
    sha = sha256_file(src)
    out = Path(a.runs_dir) / f"{a.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    md = to_markdown(res, src.as_posix(), sha)
    (out / "analysis.md").write_text(md, encoding="utf-8", newline="\n")
    (out / "analysis.json").write_text(json.dumps({"source": src.as_posix(), "source_sha256": sha, "post_hoc": True,
                                                   "class_names": CLASS_NAMES, "results": res}, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(md)
    print(f"ghi: {out}")


if __name__ == "__main__":
    main()
