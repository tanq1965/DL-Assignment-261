"""Sinh splits/cityscapes_train.txt (2975 ảnh Cityscapes train) từ data_lists/ (không cần dữ liệu).

Mỗi dòng: leftImg8bit/train/<city>/<x>_leftImg8bit.png, sắp xếp ổn định; kiểm mỗi ảnh có đúng một nhãn
*_gtFine_labelIds.png trong listing gtFine. --check-root: so thêm với ổ đĩa (cityscapes_root trong
paths_local.yaml). Dùng cho method P3 (Person B): finetune/augment trên Cityscapes train, xem
scripts/p3/.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.cityscapes_train import IMG_SUFFIX, check_cityscapes_train_path, gt_path_for_cityscapes_train  # noqa: E402
from src.engine.config import load_paths  # noqa: E402

EXPECTED = 2975


def from_listing(img_listing, gt_listing):
    imgs = sorted({l.strip() for l in Path(img_listing).read_text(encoding="utf-8").splitlines()
                   if l.strip().startswith("leftImg8bit/train/") and l.strip().endswith(IMG_SUFFIX)})
    gts = [l.strip() for l in Path(gt_listing).read_text(encoding="utf-8").splitlines()]
    gt_set = set(gts)
    for p in imgs:
        check_cityscapes_train_path(p)
        g = gt_path_for_cityscapes_train(p)
        if g not in gt_set:
            raise SystemExit(f"thiếu nhãn cho {p}: {g}")
        if gts.count(g) != 1:
            raise SystemExit(f"nhãn trùng: {g}")
    return imgs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "splits" / "cityscapes_train.txt"))
    ap.add_argument("--check-root", action="store_true")
    a = ap.parse_args()
    imgs = from_listing(ROOT / "data_lists" / "leftImg8bit_trainvaltest.txt", ROOT / "data_lists" / "gtFine_trainvaltest.txt")
    if len(imgs) != EXPECTED:
        raise SystemExit(f"số ảnh {len(imgs)} != {EXPECTED}")
    if a.check_root:
        root = Path(load_paths("local")["cityscapes_root"])
        disk = sorted(p.relative_to(root).as_posix() for p in (root / "leftImg8bit" / "train").rglob("*" + IMG_SUFFIX))
        if disk != imgs:
            raise SystemExit("danh sách trên đĩa khác listing")
        missing = [p for p in imgs if not (root / gt_path_for_cityscapes_train(p)).is_file()]
        if missing:
            raise SystemExit(f"thiếu {len(missing)} nhãn trên đĩa, vd {missing[0]}")
        print(f"đĩa khớp listing: {len(disk)} ảnh, {len(imgs)} nhãn")
    Path(a.out).write_text("\n".join(imgs) + "\n", encoding="utf-8", newline="\n")
    cities = sorted({p.split('/')[2] for p in imgs})
    print(f"ghi {a.out}: {len(imgs)} ảnh; city: {cities}")


if __name__ == "__main__":
    main()
