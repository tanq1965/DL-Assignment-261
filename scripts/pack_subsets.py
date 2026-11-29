"""Đóng gói zip con từ zip gốc (copy từng member, không giải nén ra đĩa).

  --dataset acdc        (máy cục bộ, paths_local.yaml)
      acdc_trainval_dev.zip : ảnh + nhãn labelTrainIds của ACDC train
      acdc_val_TEST.zip     : ảnh + nhãn labelTrainIds của ACDC val (TẬP TEST, chỉ mở ở G4)
      data_sample.zip       : N ảnh/điều kiện, chỉ từ ACDC train, kèm nhãn
  --dataset cityscapes  (Colab, paths_colab.yaml)
      cityscapes_val.zip    : leftImg8bit/val + gtFine/val (chỉ *_labelIds.png)

Bộ lọc là whitelist theo cấu trúc trong data_lists/. Loại tuyệt đối: ACDC test, *_ref,
Cityscapes train/test.
"""
import argparse
import random
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.acdc_listing import GT_RE, RGB_RE, gt_path_for  # noqa: E402
from src.engine.config import load_paths  # noqa: E402

CS_IMG_RE = re.compile(r"^leftImg8bit/val/[^/]+/[^/]+_leftImg8bit\.png$")
CS_GT_RE = re.compile(r"^gtFine/val/[^/]+/[^/]+_gtFine_labelIds\.png$")


def acdc_split_filter(split):
    def ok(name):
        for rx in (RGB_RE, GT_RE):
            m = rx.match(name)
            if m and m["split"] == split:
                return True
        return False
    return ok


def cityscapes_val_filter(name):
    return bool(CS_IMG_RE.match(name) or CS_GT_RE.match(name))


def select_members(zf, keep):
    """Danh sách ZipInfo thoả bộ lọc (bỏ thư mục)."""
    return [i for i in zf.infolist() if not i.is_dir() and keep(i.filename)]


def pick_sample(names, n_per_cond, seed):
    """Chọn n ảnh/điều kiện (ACDC train) theo seed. `names` là các đường dẫn ảnh rgb_anon."""
    by_cond = {}
    for n in sorted(names):
        m = RGB_RE.match(n)
        if m and m["split"] == "train":
            by_cond.setdefault(m["cond"], []).append(n)
    rng = random.Random(seed)
    out = []
    for c in sorted(by_cond):
        out += rng.sample(by_cond[c], min(n_per_cond, len(by_cond[c])))
    return sorted(out)


def check_free_space(out_dir, need_bytes, margin=1.05):
    free = shutil.disk_usage(out_dir).free
    if free < need_bytes * margin:
        raise SystemExit(f"DỪNG: không đủ dung lượng trống tại {out_dir}: "
                         f"cần ~{need_bytes*margin/1e9:.2f} GB, còn {free/1e9:.2f} GB.")


def write_subset(out_zip, sources, dry_run=False):
    """sources: list[(ZipFile, ZipInfo)]. Copy từng member sang zip mới (ZIP_STORED: PNG đã nén)."""
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    total = sum(i.file_size for _, i in sources)
    if dry_run:
        return len(sources), total
    check_free_space(out_zip.parent, total)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zo:
        for zf, info in sources:
            with zf.open(info) as src, zo.open(info.filename, "w", force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
    return len(sources), out_zip.stat().st_size


def pack_acdc(gt_zip, rgb_zip, out_dir, n_sample, seed, dry_run=False):
    rows = []
    with zipfile.ZipFile(gt_zip) as zg, zipfile.ZipFile(rgb_zip) as zr:
        for split, name in (("train", "acdc_trainval_dev.zip"), ("val", "acdc_val_TEST.zip")):
            keep = acdc_split_filter(split)
            src = [(zr, i) for i in select_members(zr, keep)] + \
                  [(zg, i) for i in select_members(zg, keep)]
            rows.append((name, *write_subset(Path(out_dir) / name, src, dry_run)))
        # data_sample: chỉ từ train
        rgb_train = select_members(zr, acdc_split_filter("train"))
        by_name = {i.filename: i for i in rgb_train}
        gt_by_name = {i.filename: i for i in select_members(zg, acdc_split_filter("train"))}
        src = []
        for n in pick_sample(list(by_name), n_sample, seed):
            src += [(zr, by_name[n]), (zg, gt_by_name[gt_path_for(n)])]
        rows.append(("data_sample.zip", *write_subset(Path(out_dir) / "data_sample.zip", src, dry_run)))
    return rows


def pack_cityscapes(gt_zip, rgb_zip, out_dir, dry_run=False):
    with zipfile.ZipFile(gt_zip) as zg, zipfile.ZipFile(rgb_zip) as zr:
        src = [(zr, i) for i in select_members(zr, cityscapes_val_filter)] + \
              [(zg, i) for i in select_members(zg, cityscapes_val_filter)]
        return [("cityscapes_val.zip", *write_subset(Path(out_dir) / "cityscapes_val.zip", src, dry_run))]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", choices=["acdc", "cityscapes"], required=True)
    ap.add_argument("--n-per-cond", type=int, default=3, help="số ảnh data_sample mỗi điều kiện")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="chỉ đếm, không ghi zip")
    a = ap.parse_args()

    if a.dataset == "acdc":
        p = load_paths("local")
        raw = Path(p["acdc_raw_dir"])
        rows = pack_acdc(raw / p["acdc_gt_zip"], raw / p["acdc_rgb_zip"], p["pack_output_dir"],
                         a.n_per_cond, a.seed, a.dry_run)
    else:
        p = load_paths("colab")
        raw = Path(p["cityscapes_raw_dir"])
        rows = pack_cityscapes(raw / p["cityscapes_gt_zip"], raw / p["cityscapes_rgb_zip"],
                               p["pack_output_dir"], a.dry_run)
    print(f"{'zip con':<24}{'số file':>10}{'dung lượng (MB)':>18}")
    for name, n, size in rows:
        print(f"{name:<24}{n:>10}{size/1e6:>18.1f}")


if __name__ == "__main__":
    main()
