"""So sánh trực quan ảnh gốc | RandomWeather | ConditionAwareWeather trên vài ảnh mỗi điều kiện ACDC
thật (fog/night/rain/snow). Định tính, khám phá nhanh (giống scripts/visualize_predictions.py) — KHÔNG
dùng để chọn cấu hình hay báo cáo số liệu. Mục đích: xem bằng mắt trước khi train dài, đặc biệt ảnh
night có bị ConditionAwareWeather làm tối/mất thêm chi tiết không (yêu cầu #3, #6 của thiết kế P2).

  python -X utf8 scripts/p1/visualize_weather_aug.py [--source data_sample|acdc_train] [--n-per-cond 3]
      [--config configs/p1/train_p2_condition_aware.yaml] [--out runs/viz_p1_weather]

Tái dùng hstack_with_labels (import trực tiếp từ scripts/visualize_predictions.py, không chép lại).
Không sửa file chung, không chạy model (chỉ ảnh, không cần checkpoint/GPU).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/ (chứa _common.py, visualize_predictions.py)

from _common import ROOT, load_config, sample_relpaths, setup_utf8  # noqa: E402
from visualize_predictions import hstack_with_labels  # noqa: E402
from src.data.acdc_listing import CONDITIONS, parse_rgb, read_listing  # noqa: E402
from src.data.p1.weather_aug import ConditionAwareWeather, RandomWeather  # noqa: E402
from src.engine.config import load_paths  # noqa: E402

PANEL_LABELS = ["anh goc", "RandomWeather", "ConditionAwareWeather"]


def pick_rel_paths(source, n_per_cond, root, splits_dir):
    if source == "data_sample":
        rel = sample_relpaths(root)
    else:
        rel = read_listing(splits_dir / "acdc_train.txt")
    by_cond = {c: [] for c in CONDITIONS}
    for p in rel:
        by_cond[parse_rgb(p)["cond"]].append(p)
    out = []
    for c in CONDITIONS:
        out.extend(sorted(by_cond[c])[:n_per_cond])
    return out


def main():
    setup_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["data_sample", "acdc_train"], default="data_sample")
    ap.add_argument("--n-per-cond", type=int, default=3)
    ap.add_argument("--config", default=str(ROOT / "configs" / "p1" / "train_p2_condition_aware.yaml"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ec = load_config(a.config)
    paths = load_paths("local")

    root = (ROOT / paths["data_sample_dir"]) if a.source == "data_sample" else Path(paths["acdc_trainval_root"])
    rel_paths = pick_rel_paths(a.source, a.n_per_cond, root, ROOT / "splits")
    if not rel_paths:
        raise SystemExit(f"Không tìm thấy ảnh nào trong --source={a.source}")

    random_weather = RandomWeather(ec["weather"])
    condition_aware = ConditionAwareWeather(ec["weather"], ec["condition_policy"])

    out_dir = Path(a.out) if a.out else ROOT / "runs" / "viz_p1_weather" / a.source
    out_dir.mkdir(parents=True, exist_ok=True)

    sheet_rows = []
    for rel in rel_paths:
        cond = parse_rgb(rel)["cond"]
        stem = Path(rel).stem.replace("_rgb_anon", "")
        im_bgr = cv2.imdecode(np.fromfile(str(root / rel), dtype=np.uint8), cv2.IMREAD_COLOR)
        im_rgb = im_bgr[:, :, ::-1].copy()
        lb_dummy = np.zeros(im_rgb.shape[:2], np.uint8)  # ảnh thuần màu, không cần nhãn thật để xem màu sắc

        rng_rand = np.random.default_rng(a.seed)
        rng_cond = np.random.default_rng(a.seed)
        im_random, _ = random_weather(im_rgb.copy(), lb_dummy, rng_rand)
        im_cond, _ = condition_aware(im_rgb.copy(), lb_dummy, rng_cond, cond)

        h, w = im_rgb.shape[:2]
        scale = 480 / w
        size = (480, int(h * scale))
        panels = [cv2.resize(p, size, interpolation=cv2.INTER_AREA)[:, :, ::-1]
                  for p in (im_rgb, im_random, im_cond)]  # RGB -> BGR để cv2.imwrite ra đúng màu
        row = hstack_with_labels(panels, [f"{cond}: {l}" if i == 0 else l for i, l in enumerate(PANEL_LABELS)])
        cv2.imwrite(str(out_dir / f"{cond}_{stem}.png"), row)
        sheet_rows.append(row)
        print(f"{cond}_{stem}.png")

    sheet = np.concatenate(sheet_rows, axis=0)
    cv2.imwrite(str(out_dir / "_contact_sheet.png"), sheet)
    print(f"-> {out_dir} ({len(sheet_rows)} anh, contact sheet: _contact_sheet.png)")


if __name__ == "__main__":
    main()
