"""Tách ACDC train thành train/validation theo ID LẦN QUAY, đều theo 4 điều kiện.

Khoá nhóm = (điều kiện, ID lần quay); ID lần quay = 4 chữ số cuối tên thư mục GoPro
(GOPRxxxx = chương đầu, GPnnxxxx = chương nn). Chỉ đọc data_lists/ (tên file).
Mỗi điều kiện: chọn tổ hợp nhóm cho validation có tổng ảnh gần 20% nhất (vét cạn);
hoà thì chọn theo seed; tối thiểu 1 nhóm ở mỗi split. Nếu một điều kiện có % validation
ngoài 20 ± 10% thì DỪNG (exit 1), không ghi split.
NGOẠI LỆ (quyết định của nhóm): rain được phép vượt cận trên vì chỉ có 3 lần quay
(0400: 240, 0402: 154, 0571: 6) nên không có tổ hợp nào gần 80 ảnh; cận dưới 10% vẫn áp dụng.
Ghi: splits/acdc_train.txt, acdc_valid.txt, acdc_test_clean.txt, acdc_split_summary.md.
acdc_test_clean.txt = ảnh ACDC val có ID lần quay KHÔNG xuất hiện trong splits/acdc_train.txt
(tập train CỦA NHÓM) cùng điều kiện (chỉ dùng tên file).
"""
import argparse
import itertools
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.acdc_listing import CONDITIONS, parse_rgb, read_listing, run_id  # noqa: E402


def group_by_run(paths, split):
    """{cond: {run_id: [path,...]}} cho split cho trước."""
    out = {c: defaultdict(list) for c in CONDITIONS}
    for p in paths:
        r = parse_rgb(p)
        if r and r["split"] == split:
            out[r["cond"]][run_id(r["seq"])].append(p)
    return {c: {k: sorted(v) for k, v in d.items()} for c, d in out.items()}


# Điều kiện được phép vượt cận trên 20 + 10% (lý do ghi trong summary).
UPPER_EXEMPT = {"rain": "chỉ có 3 lần quay (0400: 240, 0402: 154, 0571: 6 ảnh)"}
TOL = 0.10


def choose_valid_groups(sizes, frac, seed):
    """sizes: {nhóm: số ảnh}. Trả về tập nhóm cho validation (≥1 mỗi split)."""
    keys = sorted(sizes)
    total = sum(sizes.values())
    target = frac * total
    lo = (frac - TOL) * total  # cận dưới luôn áp dụng
    best, best_d = [], None
    for k in range(1, len(keys)):
        for comb in itertools.combinations(keys, k):
            if sum(sizes[s] for s in comb) < lo:
                continue
            d = abs(sum(sizes[s] for s in comb) - target)
            if best_d is None or d < best_d - 1e-9:
                best, best_d = [comb], d
            elif abs(d - best_d) <= 1e-9:
                best.append(comb)
    if not best:
        raise SystemExit("DỪNG: không có tổ hợp nhóm nào đạt cận dưới 10%.")
    return set(random.Random(seed).choice(best))


def make_splits(rgb_lines, frac=0.2, seed=42):
    groups = group_by_run(rgb_lines, "train")
    train, valid, detail = [], [], {}
    for c in CONDITIONS:
        sizes = {k: len(v) for k, v in groups[c].items()}
        vs = choose_valid_groups(sizes, frac, seed)
        detail[c] = {"train": sorted(set(sizes) - vs), "valid": sorted(vs), "sizes": sizes}
        for k, v in groups[c].items():
            (valid if k in vs else train).extend(v)
    return sorted(train), sorted(valid), detail


def out_of_range(detail, frac, tol=TOL):
    bad = {}
    for c in CONDITIONS:
        d = detail[c]
        r = sum(d["sizes"][k] for k in d["valid"]) / sum(d["sizes"].values())
        hi = float("inf") if c in UPPER_EXEMPT else frac + tol
        if not (frac - tol <= r <= hi):
            bad[c] = r
    return bad


def summary_table(detail, lines):
    seq_of = defaultdict(set)  # (cond, run) -> thư mục
    for p in lines:
        r = parse_rgb(p)
        if r and r["split"] == "train":
            seq_of[(r["cond"], run_id(r["seq"]))].add(r["seq"])
    rows = ["| điều kiện | split | số ảnh | % | số nhóm | ID lần quay: số ảnh [thư mục] |", "|---|---|---:|---:|---:|---|"]
    for c in CONDITIONS:
        d = detail[c]
        tot = sum(d["sizes"].values())
        for sp in ("train", "valid"):
            n = sum(d["sizes"][k] for k in d[sp])
            lst = ", ".join(f"{k}: {d['sizes'][k]} [{' '.join(sorted(seq_of[(c, k)]))}]" for k in d[sp])
            rows.append(f"| {c} | {sp} | {n} | {100*n/tot:.1f} | {len(d[sp])} | {lst} |")
    return "\n".join(rows)


def test_clean(lines, train_paths):
    """ACDC val có ID lần quay không nằm trong train của nhóm (cùng điều kiện).
    Trả về (danh sách ảnh, bảng báo cáo)."""
    tr_ids = defaultdict(set)
    for p in train_paths:
        r = parse_rgb(p)
        tr_ids[r["cond"]].add(run_id(r["seq"]))
    va = group_by_run(lines, "val")
    clean = []
    rows = ["| điều kiện | ảnh val | test-clean | ID lần quay của test-clean | ID lần quay chung với train của nhóm |",
            "|---|---:|---:|---|---|"]
    for c in CONDITIONS:
        nv = sum(len(v) for v in va[c].values())
        cl_ids = sorted(k for k in va[c] if k not in tr_ids[c])
        common = sorted(k for k in va[c] if k in tr_ids[c])
        clean += [p for k in cl_ids for p in va[c][k]]
        rows.append(f"| {c} | {nv} | {sum(len(va[c][k]) for k in cl_ids)} | "
                    + (", ".join(f"{k} ({len(va[c][k])})" for k in cl_ids) or "(không)") + " | "
                    + (", ".join(f"{k} ({len(va[c][k])})" for k in common) or "(không)") + " |")
    nv_all = sum(len(v) for c in CONDITIONS for v in va[c].values())
    rows.append(f"| **tổng** | {nv_all} | {len(clean)} | | |")
    return sorted(clean), "\n".join(rows)


def listing_table(lines):
    """Thư mục -> ID lần quay -> số ảnh theo split (gồm test và *_ref, chỉ đếm tên)."""
    splits = ["train", "val", "test", "train_ref", "val_ref", "test_ref"]
    cnt = defaultdict(lambda: defaultdict(int))
    import re
    rx = re.compile(r"^rgb_anon/(\w+)/(train|val|test)(_ref)?/([^/]+)/[^/]+\.png$")
    for p in lines:
        m = rx.match(p)
        if m:
            cnt[(m[1], run_id(m[4]), m[4])][m[2] + (m[3] or "")] += 1
    rows = ["| điều kiện | ID lần quay | thư mục | " + " | ".join(splits) + " |",
            "|---|---|---|" + "---:|" * len(splits)]
    for (c, rid, d) in sorted(cnt, key=lambda k: (CONDITIONS.index(k[0]), k[1], k[2])):
        rows.append(f"| {c} | {rid} | {d} | " + " | ".join(str(cnt[(c, rid, d)].get(sp, 0)) for sp in splits) + " |")
    return "\n".join(rows)


def overlap_report(lines):
    """Chỉ báo cáo: trùng ID lần quay giữa điều kiện; train ↔ val theo điều kiện."""
    tr, va = group_by_run(lines, "train"), group_by_run(lines, "val")
    allid = {c: set(tr[c]) | set(va[c]) for c in CONDITIONS}
    out = ["### Trùng ID lần quay giữa các điều kiện (mọi cặp, train+val)", "", "| cặp | ID chung |", "|---|---|"]
    for a, b in itertools.combinations(CONDITIONS, 2):
        out.append(f"| {a} – {b} | {', '.join(sorted(allid[a] & allid[b])) or '(không)'} |")
    return "\n".join(out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--listing", default=str(ROOT / "data_lists" / "rgb_anon_trainvaltest.txt"))
    ap.add_argument("--out-dir", default=str(ROOT / "splits"))
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    lines = read_listing(a.listing)
    train, valid, detail = make_splits(lines, a.frac, a.seed)
    table = summary_table(detail, lines)
    bad = out_of_range(detail, a.frac)
    if bad:
        print(table)
        print("\nDỪNG: điều kiện lệch quá 20 ± 10% -> " +
              ", ".join(f"{c}={100*r:.1f}%" for c, r in bad.items()) + ". Không ghi split.", file=sys.stderr)
        sys.exit(1)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clean, clean_table = test_clean(lines, train)
    for name, items in (("acdc_train.txt", train), ("acdc_valid.txt", valid), ("acdc_test_clean.txt", clean)):
        (out / name).write_text("\n".join(items) + "\n", encoding="utf-8", newline="\n")
    notes = "\n".join(f"- **{c}**: vượt cận trên 20 ± 10% được phép vì {why}." for c, why in UPPER_EXEMPT.items())
    text = "\n\n".join([
        f"# Tóm tắt split ACDC (khoá nhóm = điều kiện + ID lần quay; frac={a.frac}, seed={a.seed})",
        f"Tổng: train {len(train)}, valid {len(valid)}, cộng {len(train)+len(valid)}.",
        "> Mô hình cuối chỉ train trên acdc_train.txt; không train lại trên train + valid "
        "(để định nghĩa test-clean còn đúng).",
        f"**Ngoại lệ ngưỡng (quyết định của nhóm):**\n{notes}",
        table,
        "### Tập test-clean (ACDC val, ID lần quay không có trong acdc_train.txt cùng điều kiện)",
        clean_table,
        "### Thư mục -> ID lần quay -> số ảnh (test và *_ref chỉ đếm tên)",
        listing_table(lines),
        overlap_report(lines),
    ]) + "\n"
    (out / "acdc_split_summary.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
