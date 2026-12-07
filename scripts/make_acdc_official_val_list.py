"""Sinh danh sách ĐẦY ĐỦ (406 ảnh) của ACDC val CHÍNH THỨC — split 'val' trong cấu trúc gốc ACDC
(rgb_anon/<cond>/val/<seq>/...). KHÁC `splits/acdc_test_clean.txt` (267 ảnh, chỉ tập con không trùng ID
lần quay với `splits/acdc_train.txt`).

QUAN TRỌNG — phân biệt thuật ngữ (đọc trước khi dùng file sinh ra):
- Đây là **ACDC validation split chính thức** (406 ảnh, có nhãn, tải công khai cùng ACDC train) — nhóm
  dùng làm "test" nội bộ (chạy MỘT LẦN duy nhất ở đánh giá cuối, xem docs/protocol.md).
- Đây KHÔNG PHẢI ACDC benchmark test set (2.000 ảnh, không có nhãn công khai, chỉ nộp qua hệ thống
  benchmark online) — dự án KHÔNG đánh giá trên test set đó (không có nhãn để tính mIoU offline).

Chỉ đọc `data_lists/` (tên file, giống `scripts/make_splits.py`), không đọc ảnh/nhãn thật. Ghi
`splits/acdc_val_official_406.txt` (406 dòng, sort) và in báo cáo overlap (không ghi đè nếu không khớp
kỳ vọng).

  python -X utf8 scripts/make_acdc_official_val_list.py
"""
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.acdc_listing import CONDITIONS, parse_rgb, read_listing, run_id  # noqa: E402

EXPECTED_TOTAL = 406
EXPECTED_PER_CONDITION = {"fog": 100, "night": 106, "rain": 100, "snow": 100}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    listing_path = ROOT / "data_lists" / "rgb_anon_trainvaltest.txt"
    lines = read_listing(listing_path)

    val_paths = []
    per_cond = defaultdict(list)
    for p in lines:
        r = parse_rgb(p)
        if r and r["split"] == "val":
            val_paths.append(p)
            per_cond[r["cond"]].append(p)
    val_paths = sorted(val_paths)

    cnt = {c: len(per_cond[c]) for c in CONDITIONS}
    print(f"tổng ảnh val chính thức (split=='val'): {len(val_paths)}")
    print(f"theo điều kiện: {cnt}")
    if len(val_paths) != EXPECTED_TOTAL or cnt != EXPECTED_PER_CONDITION:
        print(f"DỪNG: kỳ vọng tổng={EXPECTED_TOTAL} theo điều kiện={EXPECTED_PER_CONDITION}, "
              f"đo được tổng={len(val_paths)} theo điều kiện={cnt}. KHÔNG ghi file.", file=sys.stderr)
        sys.exit(1)

    # Verify KHÔNG trùng đường dẫn ảnh với acdc_train.txt / acdc_valid.txt (train+valid của nhóm).
    train_set = set(read_listing(ROOT / "splits" / "acdc_train.txt"))
    valid_set = set(read_listing(ROOT / "splits" / "acdc_valid.txt"))
    val_set = set(val_paths)
    overlap_train = val_set & train_set
    overlap_valid = val_set & valid_set
    print(f"trùng đường dẫn ảnh với acdc_train.txt: {len(overlap_train)} (phải = 0)")
    print(f"trùng đường dẫn ảnh với acdc_valid.txt: {len(overlap_valid)} (phải = 0)")
    if overlap_train or overlap_valid:
        print("DỪNG: có ảnh trùng giữa val chính thức và train/valid của nhóm — không ghi file.",
              file=sys.stderr)
        sys.exit(1)

    # Báo cáo (không chặn) overlap ở MỨC ID LẦN QUAY (scene-level) với acdc_train.txt — đã biết và tài
    # liệu hoá ở splits/acdc_split_summary.md (đây là lý do acdc_test_clean.txt chỉ có 267/406 ảnh).
    train_run_ids = defaultdict(set)
    for p in train_set:
        r = parse_rgb(p)
        if r:
            train_run_ids[r["cond"]].add(run_id(r["seq"]))
    n_scene_overlap = 0
    for c in CONDITIONS:
        for p in per_cond[c]:
            r = parse_rgb(p)
            if run_id(r["seq"]) in train_run_ids[c]:
                n_scene_overlap += 1
    print(f"ảnh val chính thức có CÙNG ID lần quay (scene) với acdc_train.txt (đã biết, xem "
          f"splits/acdc_split_summary.md mục test-clean): {n_scene_overlap}/{len(val_paths)} "
          f"(406 - 267 = {EXPECTED_TOTAL - 267} ảnh test-clean bị loại đúng vì lý do này)")

    out = ROOT / "splits" / "acdc_val_official_406.txt"
    out.write_text("\n".join(val_paths) + "\n", encoding="utf-8", newline="\n")
    print(f"đã ghi {out} ({len(val_paths)} dòng)")


if __name__ == "__main__":
    main()
