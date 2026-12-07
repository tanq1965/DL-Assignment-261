"""Chọn checkpoint Stage 2 tốt nhất cho P4a (Person B), tiêu chí: mIoU tổng cao nhất trên acdc_valid.

KHÔNG train, KHÔNG eval — chỉ đọc lại các metrics.json đã có (sinh bởi
scripts/p1/eval_p1_weather_consistency.py --dataset acdc_valid --model-ckpt <mỗi checkpoint Stage 2>,
xem docs/P4A_PLAN.md). Dùng sau khi đã chạy eval cho từng checkpoint đã lưu của Stage 2
(model_epoch5.pt, model_epoch10.pt, ..., model_final.pt).

  python -X utf8 scripts/p4/select_best_stage2_checkpoint.py \
      runs/eval_p1_acdc_valid_<ts1>/metrics.json runs/eval_p1_acdc_valid_<ts2>/metrics.json ...
  python -X utf8 scripts/p4/select_best_stage2_checkpoint.py --glob "runs/eval_p1_acdc_valid_2026120*/metrics.json"
  python -X utf8 scripts/p4/select_best_stage2_checkpoint.py ... --out runs/p4a_stage2_selection.json

Mỗi metrics.json phải có khoá "dataset": "acdc_valid", "model_ckpt", "model_ckpt_sha256", "miou",
"pixel_acc" (đúng định dạng của eval_p1_weather_consistency.py, docs/HANDOFF.md §3).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_entries(paths):
    entries = []
    for p in paths:
        p = Path(p)
        with open(p, encoding="utf-8") as f:
            m = json.load(f)
        if m.get("dataset") != "acdc_valid":
            raise SystemExit(f"DỪNG: {p} không phải eval acdc_valid (dataset={m.get('dataset')})")
        if "model_ckpt" not in m:
            raise SystemExit(f"DỪNG: {p} không có khoá model_ckpt (không phải eval của checkpoint đã train)")
        try:
            metrics_rel = p.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            metrics_rel = str(p)
        entries.append({
            "metrics_json": metrics_rel,
            "model_ckpt": m["model_ckpt"], "model_ckpt_sha256": m["model_ckpt_sha256"],
            "miou": m["miou"], "pixel_acc": m["pixel_acc"],
        })
    return entries


def pick_best(entries):
    if not entries:
        raise SystemExit("DỪNG: không có entry nào để chọn")
    return max(entries, key=lambda e: e["miou"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics_json", nargs="*", help="đường dẫn metrics.json của mỗi lần eval acdc_valid")
    ap.add_argument("--glob", help="glob pattern thay cho liệt kê tay (ví dụ runs/eval_p1_acdc_valid_*/metrics.json)")
    ap.add_argument("--out", help="nếu có, ghi tóm tắt + checkpoint được chọn vào file JSON này")
    a = ap.parse_args()
    paths = list(a.metrics_json)
    if a.glob:
        paths += sorted(glob.glob(a.glob))
    if not paths:
        raise SystemExit("DỪNG: cần ít nhất 1 đường dẫn metrics.json (liệt kê tay hoặc --glob)")
    entries = load_entries(paths)
    entries.sort(key=lambda e: e["miou"], reverse=True)
    print(f"{'miou(%)':>8} {'pixel_acc(%)':>13}  model_ckpt")
    for e in entries:
        print(f"{e['miou']*100:8.2f} {e['pixel_acc']*100:13.2f}  {e['model_ckpt']}")
    best = pick_best(entries)
    print(f"\nTỐT NHẤT (mIoU acdc_valid cao nhất): {best['model_ckpt']}")
    print(f"sha256={best['model_ckpt_sha256']}")
    print(f"-> điền đường dẫn này vào init_ckpt của configs/p4/train_p4a_stage3_acdc_finetune.yaml")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"criterion": "max miou on acdc_valid", "entries": entries, "selected": best}, f,
                       ensure_ascii=False, indent=2)
        print(f"đã ghi {a.out}")


if __name__ == "__main__":
    main()
