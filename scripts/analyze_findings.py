"""Tài liệu hoá "mô hình gốc (B0) yếu ở đâu" từ các metrics.json đã có. Chỉ đọc JSON (và log.txt cạnh nó); KHÔNG chạy mô hình,
KHÔNG đọc ảnh. Mọi số trong tài liệu do script này sinh; đầu ra tất định (không ghi thời điểm sinh).

  python -X utf8 scripts/analyze_findings.py --b0-acdc RUN --b0-cityscapes RUN [--b0-cityscapes-alt RUN] \\
      --b1-momentum RUN --b1-pooled1 RUN --b1-exact RUN --out docs/FINDINGS_B0.md [--expect ROLE=TIỀN_TỐ_SHA256 ...]

RUN là thư mục run hoặc đường dẫn metrics.json. Script in sha256 của từng metrics.json; --expect sai tiền tố thì dừng (mã 2).

Định nghĩa ghi trước (không đổi sau khi thấy kết quả):
 1. IoU và mIoU tính lại từ confusion_matrix (hàng = nhãn thật, cột = dự đoán) theo TP/(TP+FP+FN); phải khớp khoá `iou`/`miou`
    trong metrics.json (sai lệch > 1e-9 thì lỗi). Lớp có TP+FP+FN = 0 hiển thị "–", không vào trung bình. Không dùng iou_plus1.
 2. Mức giảm = IoU Cityscapes val (B0) - IoU ACDC valid tổng (B0), điểm phần trăm; hai tập khác nhau, không diễn giải thành nguyên nhân.
 3. Cờ † (chỉ hiển thị): điểm ảnh nhãn thật của lớp trong điều kiện < 0,1% tổng điểm ảnh có nhãn của điều kiện.
 4. Cặp nhầm lẫn: ô ngoài đường chéo, top-10 mỗi điều kiện theo số điểm ảnh giảm dần (hoà: chỉ số lớp thật rồi chỉ số lớp dự đoán tăng dần).
 5. Lớp yếu = IoU < 5%.
 6. B1 so với B0: hiệu điểm phần trăm; B1 exact là biến thể chính, momentum và pooled1 là độ nhạy.
"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import analyze_confusion as ac  # noqa: E402  (dùng lại analyze, CLASS_NAMES, sha256_file)

CLASS_NAMES = ac.CLASS_NAMES
CONDS = ["fog", "night", "rain", "snow"]
ROLES = ["b0_acdc", "b0_cityscapes", "b0_cityscapes_alt", "b1_momentum", "b1_pooled1", "b1_exact"]
TOL = 1e-9              # sai lệch tối đa giữa IoU tính lại và khoá `iou`/`miou`
LOW_SUPPORT_PER_MILLE = 1   # † khi điểm ảnh nhãn thật * 1000 < tổng điểm ảnh có nhãn (tức < 0,1%)
WEAK_IOU = 0.05
TOP_PAIRS = 10
NAN = float("nan")


class ConsistencyError(ValueError):
    pass


# ---------------------------------------------------------------- đọc run
def resolve_metrics(p):
    p = Path(p)
    return p / "metrics.json" if p.is_dir() else p


def parse_log(metrics_path):
    """(ngày đầu tiên trong log.txt hoặc None, dòng GPU hoặc None, dòng torch hoặc None) từ log.txt cạnh metrics.json."""
    log = Path(metrics_path).parent / "log.txt"
    if not log.is_file():
        return None, None, None
    date, gpu, torch_line = None, None, None
    for line in log.read_text(encoding="utf-8").splitlines():
        if date is None and line.startswith("[") and "]" in line:
            date = line[1:11]
        body = line.split("] ", 1)[1] if line.startswith("[") and "] " in line else line
        if gpu is None and body.startswith("GPU:"):
            gpu = body
        if torch_line is None and body.startswith("torch "):
            torch_line = body
    return date, gpu, torch_line


def load_run(path, role):
    mp = resolve_metrics(path)
    raw = mp.read_bytes()
    metrics = json.loads(raw)
    mats = {"total": np.array(metrics["confusion_matrix"], dtype=np.int64)}
    for c in CONDS:
        if "per_condition" in metrics and c in metrics["per_condition"]:
            mats[c] = np.array(metrics["per_condition"][c]["confusion_matrix"], dtype=np.int64)
    date, gpu, torch_line = parse_log(mp)
    return {"role": role, "name": mp.parent.name, "path": mp, "sha256": hashlib.sha256(raw).hexdigest(),
            "metrics": metrics, "mats": mats, "date": date, "gpu": gpu, "torch": torch_line}


# ---------------------------------------------------------------- kiểm khớp
def check_block(block, mat, label):
    """So IoU/miou/n_classes_in_mean tính lại từ ma trận với khoá `iou`, `miou`, `n_classes_in_mean` của block.
    Trả về (số giá trị đã kiểm, sai lệch lớn nhất). Sai lệch > TOL thì ConsistencyError (không im lặng)."""
    r = ac.analyze({"x": mat})["x"]
    n, worst = 0, 0.0

    def cmp(a, b, what):
        nonlocal n, worst
        n += 1
        if math.isnan(a) != math.isnan(b):
            raise ConsistencyError(f"{label}: {what} lệch (tính lại={a}, trong file={b})")
        if not math.isnan(a):
            d = abs(a - b)
            worst = max(worst, d)
            if d > TOL:
                raise ConsistencyError(f"{label}: {what} lệch {d:.3e} > {TOL} (tính lại={a}, trong file={b})")

    for k, name in enumerate(CLASS_NAMES):
        cmp(r["iou"][k], float(block["iou"][name]), f"IoU {name}")
    cmp(r["miou_all"], float(block["miou"]), "miou")
    if int(block["n_classes_in_mean"]) != r["n_classes_in_mean"]:
        raise ConsistencyError(f"{label}: n_classes_in_mean lệch")
    return n, worst


def check_run(run):
    """Kiểm tổng và từng điều kiện có trong file. Trả về (số khối, số giá trị, sai lệch lớn nhất)."""
    m = run["metrics"]
    blocks = [("total", m)] + [(c, m["per_condition"][c]) for c in CONDS if c in run["mats"] and c != "total" and "per_condition" in m]
    n_val, worst = 0, 0.0
    for c, block in blocks:
        n, w = check_block(block, run["mats"][c], f"{run['name']}[{c}]")
        n_val, worst = n_val + n, max(worst, w)
    return len(blocks), n_val, worst


# ---------------------------------------------------------------- tính toán
def iou_list(mat):
    return ac.analyze({"x": mat})["x"]["iou"]


def low_support(support, total):
    """† khi số điểm ảnh nhãn thật < 0,1% tổng (so sánh số nguyên, biên 0,1% đúng thì KHÔNG đánh †)."""
    return total > 0 and int(support) * 1000 < int(total) * LOW_SUPPORT_PER_MILLE


def drop_rows(cs_iou, ac_iou):
    """[(k, iou_cs, iou_ac, mức giảm hoặc None)] sắp: mức giảm giảm dần (hoà: chỉ số lớp tăng dần); lớp thiếu giá trị ở cuối theo chỉ số lớp."""
    rows = []
    for k in range(len(CLASS_NAMES)):
        a, b = cs_iou[k], ac_iou[k]
        ok = not (math.isnan(a) or math.isnan(b))
        rows.append((k, a, b, (a - b) if ok else None))
    return sorted(rows, key=lambda r: (r[3] is None, -(r[3] if r[3] is not None else 0.0), r[0]))


def top_pairs(mat, k=TOP_PAIRS):
    """[(i, j, số điểm ảnh, % so với tổng hàng i)] ô ngoài đường chéo, số điểm ảnh giảm dần (hoà: i rồi j tăng dần)."""
    mat = np.asarray(mat, dtype=np.int64)
    rows = mat.sum(axis=1)
    cells = [(i, j, int(mat[i, j])) for i in range(mat.shape[0]) for j in range(mat.shape[1]) if i != j and mat[i, j] > 0]
    cells.sort(key=lambda t: (-t[2], t[0], t[1]))
    return [(i, j, c, 100.0 * c / int(rows[i])) for i, j, c in cells[:k]]


def most_predicted_as(mat, i):
    """(lớp dự đoán nhiều nhất ngoài chính nó, số điểm ảnh, % hàng) cho lớp thật i; None nếu không có."""
    mat = np.asarray(mat, dtype=np.int64)
    row = mat[i].copy()
    total = int(row.sum())
    row[i] = 0
    if total == 0 or row.max() == 0:
        return None
    j = int(np.argmax(row))  # argmax lấy chỉ số nhỏ nhất khi hoà
    return j, int(row[j]), 100.0 * int(row[j]) / total


def weak_classes(iou, thresh=WEAK_IOU):
    return [k for k, v in enumerate(iou) if not math.isnan(v) and v < thresh]


def lowest_iou_class(iou):
    vals = [(v, k) for k, v in enumerate(iou) if not math.isnan(v)]
    return min(vals)[1] if vals else None  # hoà: chỉ số lớp nhỏ hơn


# ---------------------------------------------------------------- định dạng
def pct(x, digits=2):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.{digits}f}"


def sgn(x):
    return "–" if x is None else f"{x * 100:+.2f}"


def num(n):
    return f"{int(n):,}"


def table(headers, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(headers) - 1)
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def night_recordings(metrics):
    """Tập ID recording (tên thư mục sequence) của điều kiện night trong danh sách ảnh `metrics["list"]` (chỉ đọc tên file);
    None nếu không đọc được danh sách."""
    lst = metrics.get("list")
    if not lst or not (ROOT / lst).is_file():
        return None
    seqs = set()
    for line in (ROOT / lst).read_text(encoding="utf-8").splitlines():
        parts = line.strip().replace("\\", "/").split("/")
        if len(parts) >= 5 and parts[1] == "night":
            seqs.add(parts[3])
    return sorted(seqs)


def night_note(metrics):
    seqs = night_recordings(metrics)
    if seqs is None:
        return "Không đọc được danh sách ảnh để đếm số recording của night."
    if len(seqs) == 1:
        return f"Night trong validation chỉ có một recording ({seqs[0]}), nên số của night phụ thuộc nhiều vào một cảnh quay."
    return f"Night trong validation có {len(seqs)} recording ({', '.join(seqs)})."


# ---------------------------------------------------------------- phân tích tổng hợp
def build_data(runs):
    """Gom mọi đại lượng cần cho tài liệu từ các run đã nạp (dict role -> run)."""
    d = {"runs": runs}
    cs, acv = runs["b0_cityscapes"], runs["b0_acdc"]
    d["cs_iou"] = iou_list(cs["mats"]["total"])
    d["ac_iou"] = {c: iou_list(acv["mats"][c]) for c in ["total"] + CONDS}
    d["ac_support"] = {c: acv["mats"][c].sum(axis=1) for c in ["total"] + CONDS}
    d["ac_labeled"] = {c: int(acv["mats"][c].sum()) for c in ["total"] + CONDS}
    d["drops"] = drop_rows(d["cs_iou"], d["ac_iou"]["total"])
    d["b1"] = {}
    for role in ("b1_exact", "b1_momentum", "b1_pooled1"):
        r = runs[role]
        d["b1"][role] = {"total": iou_list(r["mats"]["total"]),
                         "miou": {c: r["metrics"]["miou"] if c == "total" else r["metrics"]["per_condition"][c]["miou"]
                                  for c in ["total"] + CONDS}}
    d["b0_miou"] = {c: acv["metrics"]["miou"] if c == "total" else acv["metrics"]["per_condition"][c]["miou"] for c in ["total"] + CONDS}
    return d


def observations(d):
    """Danh sách câu quan sát sinh từ khuôn mẫu: chỉ mô tả số trong các bảng, kèm mục tham chiếu. Không có lời giải thích."""
    runs = d["runs"]
    cs_m, ac_m = runs["b0_cityscapes"]["metrics"]["miou"], runs["b0_acdc"]["metrics"]["miou"]
    out = [f"mIoU của B0: Cityscapes val {pct(cs_m)}%, ACDC valid {pct(ac_m)}%, hiệu {sgn(cs_m - ac_m)} điểm (mục 1)."]
    valid = [r for r in d["drops"] if r[3] is not None]
    top3 = ", ".join(f"{CLASS_NAMES[k]} ({sgn(dr)})" for k, _, _, dr in valid[:3])
    out.append(f"Ba lớp có mức giảm lớn nhất (Cityscapes − ACDC, điểm): {top3} (mục 1).")
    neg = [r for r in valid if r[3] < 0]
    if neg:
        out.append("Lớp có IoU ACDC cao hơn Cityscapes: " + ", ".join(f"{CLASS_NAMES[k]} ({sgn(dr)})" for k, _, _, dr in
                                                                    sorted(neg, key=lambda r: (r[3], r[0]))) + " (mục 1).")
    else:
        out.append("Không lớp nào có IoU ACDC cao hơn Cityscapes (mục 1).")
    miou_c = {c: d["b0_miou"][c] for c in CONDS}
    hi = max(CONDS, key=lambda c: (miou_c[c], -CONDS.index(c)))
    lo = min(CONDS, key=lambda c: (miou_c[c], CONDS.index(c)))
    out.append(f"mIoU theo điều kiện (B0): cao nhất {hi} {pct(miou_c[hi])}%, thấp nhất {lo} {pct(miou_c[lo])}% (mục 2).")
    nw = {c: len(weak_classes(d["ac_iou"][c])) for c in CONDS}
    nd = {c: sum(1 for k in weak_classes(d["ac_iou"][c]) if low_support(d["ac_support"][c][k], d["ac_labeled"][c])) for c in CONDS}
    parts = [f"{c} {nw[c]} (trong đó {nd[c]} có †)" if i == 0 else f"{c} {nw[c]} ({nd[c]} có †)" for i, c in enumerate(CONDS)]
    out.append("Số lớp có IoU < 5% (B0): " + ", ".join(parts)
               + " (mục 5); lớp † có dưới 0,1% điểm ảnh có nhãn của điều kiện (mục 3).")
    for c in CONDS:
        tp1 = top_pairs(runs["b0_acdc"]["mats"][c], 1)
        if not tp1:
            out.append(f"Không có ô nhầm lẫn ngoài đường chéo ở {c} (B0) (mục 4).")
            continue
        i, j, cnt, p = tp1[0]
        out.append(f"Cặp nhầm lẫn lớn nhất ở {c} (B0): {CLASS_NAMES[i]} → {CLASS_NAMES[j]}, {num(cnt)} điểm ảnh, "
                   f"{p:.2f}% số điểm ảnh nhãn thật của {CLASS_NAMES[i]} (mục 4).")
    b0t = d["b0_miou"]["total"]
    dd = {r: d["b1"][r]["miou"]["total"] - b0t for r in d["b1"]}
    out.append(f"mIoU tổng B1 − B0 (điểm): exact {sgn(dd['b1_exact'])}, momentum {sgn(dd['b1_momentum'])}, "
               f"pooled1 {sgn(dd['b1_pooled1'])} (mục 6).")
    ex = d["b1"]["b1_exact"]["miou"]
    out.append("mIoU theo điều kiện, B1 exact − B0 (điểm): " + ", ".join(f"{c} {sgn(ex[c] - d['b0_miou'][c])}" for c in CONDS) + " (mục 6).")
    nb = len(CLASS_NAMES)
    b0i = d["ac_iou"]["total"]
    delta = {r: [d["b1"][r]["total"][k] - b0i[k] for k in range(nb)] for r in d["b1"]}
    allneg = [k for k in range(nb) if all(not math.isnan(delta[r][k]) and delta[r][k] < 0 for r in delta)]
    if allneg:
        out.append("Lớp có IoU tổng thấp hơn B0 ở cả ba biến thể B1: " + ", ".join(
            f"{CLASS_NAMES[k]} (exact {sgn(delta['b1_exact'][k])}, momentum {sgn(delta['b1_momentum'][k])}, "
            f"pooled1 {sgn(delta['b1_pooled1'][k])})" for k in allneg) + " (mục 6).")
    else:
        out.append("Không lớp nào có IoU tổng thấp hơn B0 ở cả ba biến thể B1 (mục 6).")
    ranked = sorted([k for k in range(nb) if not math.isnan(delta["b1_exact"][k])], key=lambda k: (-delta["b1_exact"][k], k))
    out.append("Ba lớp có IoU tổng tăng nhiều nhất với B1 exact (điểm): " + ", ".join(
        f"{CLASS_NAMES[k]} ({sgn(delta['b1_exact'][k])})" for k in ranked[:3]) + " (mục 6).")
    return out


# ---------------------------------------------------------------- tài liệu
def render(runs, git_info, command, check_summary, sha_alt_same=None):
    d = build_data(runs)
    cs, acv = runs["b0_cityscapes"], runs["b0_acdc"]
    L = ["# FINDINGS_B0: mô hình gốc (B0) yếu ở đâu", "",
         "Tài liệu nội bộ, tiếng Việt. Mọi con số do `scripts/analyze_findings.py` sinh từ các `metrics.json` đã có; "
         "không chạy lại mô hình, không đọc ảnh, không dùng tập test ACDC. Chỉ mô tả số liệu, không diễn giải thành nguyên nhân. "
         "Số thập phân dùng dấu chấm; hàng nghìn dùng dấu phẩy; IoU và mIoU tính bằng phần trăm; các hiệu và mức giảm tính từ giá trị chưa làm tròn, "
         "nên có thể lệch 0.01 so với hiệu của hai số đã làm tròn trong bảng.", ""]

    # 0. Nguồn
    L += ["## 0. Nguồn", ""]
    rows = []
    for role in ROLES:
        if role in runs:
            r = runs[role]
            rows.append([role, f"`{r['name']}`", f"`{r['sha256']}`", r["date"] or "–"])
    L += table(["Vai trò", "Thư mục run", "sha256 `metrics.json`", "Ngày chạy (từ log.txt)"], rows, ["---", "---", "---", "---"])
    L += ["", "Máy và phiên bản (dòng `GPU:` và `torch` trong `log.txt` của từng run; `metrics.json` không có thông tin máy):", ""]
    seen = []
    for role in ROLES:
        if role in runs:
            r = runs[role]
            info = (r["gpu"] or "(không có log.txt hoặc không có dòng GPU; theo ghi chú README: RTX 3050 Laptop)",
                    r["torch"] or "(không có dòng torch)")
            seen.append((role, info))
    groups = {}
    for role, info in seen:
        groups.setdefault(info, []).append(role)
    for info in sorted(groups):
        L.append(f"- {', '.join(groups[info])}: {info[0]}; {info[1]}")
    L += ["", f"Commit (`git rev-parse HEAD`) lúc sinh tài liệu: `{git_info['head']}`.",
          "File chưa commit lúc sinh (`git status --short`, không tính chính tài liệu này): "
          + (", ".join(f"`{x}`" for x in git_info["dirty"]) if git_info["dirty"] else "không có") + ".", "",
          "Kiểm khớp IoU/mIoU tính lại từ `confusion_matrix` với khoá `iou`/`miou` (công thức chuẩn TP/(TP+FP+FN); "
          "không dùng `iou_plus1`): " + check_summary, ""]
    if sha_alt_same is not None:
        L += [f"Bản Cityscapes thứ hai (`b0_cityscapes_alt`) có cùng `confusion_matrix` với bản chính: {'có' if sha_alt_same else 'KHÔNG'}.", ""]
    L += ["Lệnh sinh tài liệu này:", "", "```", command, "```", ""]

    # 1
    L += ["## 1. Cityscapes val so với ACDC valid (B0)", "",
          f"mIoU: Cityscapes val {pct(cs['metrics']['miou'])} ({cs['metrics']['n_images']} ảnh), ACDC valid {pct(acv['metrics']['miou'])} "
          f"({acv['metrics']['n_images']} ảnh). Pixel acc: Cityscapes val {pct(cs['metrics']['pixel_acc'])}, ACDC valid {pct(acv['metrics']['pixel_acc'])}.",
          "", "Mức giảm = IoU Cityscapes val − IoU ACDC valid (tổng), đơn vị điểm phần trăm. Hai tập khác số ảnh và phân bố lớp; "
          "số này mô tả chênh lệch, không phải bằng chứng về nguyên nhân. "
          "Sắp theo mức giảm giảm dần; hoà thì theo chỉ số lớp tăng dần; lớp thiếu IoU ở một trong hai tập ("
          "TP+FP+FN = 0) để cuối bảng theo chỉ số lớp.", ""]
    L += table(["Lớp", "IoU Cityscapes val", "IoU ACDC valid", "Mức giảm (điểm)"],
               [[CLASS_NAMES[k], pct(a), pct(b), sgn(dr)] for k, a, b, dr in d["drops"]])

    # 2
    L += ["", "## 2. Theo điều kiện (B0, ACDC valid)", "",
          night_note(acv["metrics"]) + " "
          "`n_classes_in_mean` là số lớp có TP+FP+FN > 0 (vào trung bình).", ""]
    rows = []
    for c in ["total"] + CONDS:
        blk = acv["metrics"] if c == "total" else acv["metrics"]["per_condition"][c]
        rows.append([("tổng" if c == "total" else c), blk["n_images"], pct(blk["miou"]), pct(blk["pixel_acc"]),
                     num(d["ac_labeled"][c]), blk["n_classes_in_mean"]])
    L += table(["Điều kiện", "Số ảnh", "mIoU", "Pixel acc", "Điểm ảnh có nhãn", "n_classes_in_mean"], rows)

    # 3
    L += ["", "## 3. IoU 19 lớp × 4 điều kiện (B0, ACDC valid)", "",
          "† = số điểm ảnh nhãn thật của lớp trong điều kiện đó < 0,1% tổng điểm ảnh có nhãn của điều kiện (hỗ trợ rất nhỏ, "
          "IoU nhiễu). † chỉ để hiển thị: lớp không bị loại khỏi trung bình hay xếp hạng. Lớp theo thứ tự chỉ số lớp.", ""]
    rows = []
    for k, n in enumerate(CLASS_NAMES):
        cells = []
        for c in CONDS:
            flag = " †" if low_support(d["ac_support"][c][k], d["ac_labeled"][c]) else ""
            cells.append(pct(d["ac_iou"][c][k]) + flag)
        rows.append([n] + cells)
    L += table(["Lớp"] + CONDS, rows)
    L += ["", "Điểm ảnh nhãn thật của từng lớp theo điều kiện (và % tổng điểm ảnh có nhãn của điều kiện):", ""]
    rows = []
    for k, n in enumerate(CLASS_NAMES):
        rows.append([n] + [f"{num(d['ac_support'][c][k])} ({100.0 * int(d['ac_support'][c][k]) / d['ac_labeled'][c]:.3f}%)" for c in CONDS])
    L += table(["Lớp"] + CONDS, rows)

    # 4
    L += ["", "## 4. Top-10 cặp nhầm lẫn mỗi điều kiện (B0, ACDC valid)", "",
          "Ô ngoài đường chéo của confusion matrix của điều kiện, theo số điểm ảnh giảm dần (hoà: chỉ số lớp thật rồi lớp dự đoán tăng dần). "
          "Tỉ lệ = số điểm ảnh của ô / tổng điểm ảnh nhãn thật của lớp thật. † ở lớp thật theo định nghĩa mục 3.", ""]
    for c in CONDS:
        L += [f"### {c}", ""]
        rows = []
        for n, (i, j, cnt, p) in enumerate(top_pairs(acv["mats"][c]), 1):
            flag = " †" if low_support(d["ac_support"][c][i], d["ac_labeled"][c]) else ""
            rows.append([n, f"{CLASS_NAMES[i]}{flag}", CLASS_NAMES[j], num(cnt), f"{p:.2f}"])
        L += table(["#", "Lớp thật", "Lớp dự đoán", "Số điểm ảnh", "% số điểm ảnh của lớp thật"], rows, ["---:", "---", "---", "---:", "---:"])
        L.append("")

    # 5
    L += ["## 5. Lớp có IoU < 5% mỗi điều kiện (B0, ACDC valid)", "",
          "Ngưỡng 5% đặt trước. † theo mục 3. Cột cuối: lớp dự đoán nhiều nhất ngoài chính nó cho lớp thật đó (hoà: chỉ số nhỏ hơn).", ""]
    rows = []
    for c in CONDS:
        wk = weak_classes(d["ac_iou"][c])
        if not wk:
            rows.append([c, "(không có)", "–", "–", "–"])
        for k in wk:
            flag = " †" if low_support(d["ac_support"][c][k], d["ac_labeled"][c]) else ""
            mp = most_predicted_as(acv["mats"][c], k)
            rows.append([c, f"{CLASS_NAMES[k]}{flag}", pct(d["ac_iou"][c][k]), num(d["ac_support"][c][k]),
                         "–" if mp is None else f"{CLASS_NAMES[mp[0]]} ({mp[2]:.2f}%)"])
    L += table(["Điều kiện", "Lớp", "IoU", "Điểm ảnh nhãn thật", "Dự đoán nhiều nhất thành (% hàng)"], rows,
               ["---", "---", "---:", "---:", "---"])
    L += ["", "IoU thấp nhất mỗi điều kiện (mô tả, không xếp hạng):", ""]
    rows = []
    for c in CONDS:
        k = lowest_iou_class(d["ac_iou"][c])
        flag = " †" if k is not None and low_support(d["ac_support"][c][k], d["ac_labeled"][c]) else ""
        rows.append([c, "–" if k is None else CLASS_NAMES[k] + flag, "–" if k is None else pct(d["ac_iou"][c][k])])
    L += table(["Điều kiện", "Lớp có IoU thấp nhất", "IoU"], rows, ["---", "---", "---:"])

    # 6
    L += ["", "## 6. B1 so với B0 (ACDC valid)", "",
          "B1 exact là biến thể chính; momentum và pooled1 là độ nhạy. Hiệu = B1 − B0, điểm phần trăm.", ""]
    names = [("B0", None), ("B1 exact (chính)", "b1_exact"), ("B1 momentum (độ nhạy)", "b1_momentum"), ("B1 pooled1 (độ nhạy)", "b1_pooled1")]
    rows = []
    for label, role in names:
        mi = d["b0_miou"] if role is None else d["b1"][role]["miou"]
        rows.append([label] + [pct(mi[c]) for c in ["total"] + CONDS])
    L += table(["mIoU"] + ["tổng"] + CONDS, rows)
    L += ["", "Hiệu mIoU (B1 − B0):", ""]
    rows = []
    for label, role in names[1:]:
        mi = d["b1"][role]["miou"]
        rows.append([label] + [sgn(mi[c] - d["b0_miou"][c]) for c in ["total"] + CONDS])
    L += table(["Biến thể"] + ["tổng"] + CONDS, rows)
    L += ["", "IoU từng lớp (tổng, ACDC valid), thứ tự chỉ số lớp; hiệu của exact (chính) cùng hiệu của hai độ nhạy:", ""]
    rows = []
    b0i = d["ac_iou"]["total"]
    for k, n in enumerate(CLASS_NAMES):
        ex = d["b1"]["b1_exact"]["total"][k]
        rows.append([n, pct(b0i[k]), pct(ex),
                     sgn(ex - b0i[k]) if not (math.isnan(ex) or math.isnan(b0i[k])) else "–",
                     sgn(d["b1"]["b1_momentum"]["total"][k] - b0i[k]), sgn(d["b1"]["b1_pooled1"]["total"][k] - b0i[k])])
    L += table(["Lớp", "B0", "B1 exact", "Δ exact", "Δ momentum", "Δ pooled1"], rows)

    # 7
    L += ["", "## 7. Quan sát", "", "Mỗi dòng chỉ nêu số lấy từ bảng ở mục tham chiếu.", ""]
    L += [f"- {o}" for o in observations(d)]

    # 8
    L += ["", "## 8. Hạn chế", "",
          "- Chưa phân tích nguyên nhân của bất kỳ số nào ở trên; tài liệu chỉ mô tả.",
          f"- Số ảnh nhỏ: ACDC valid {acv['metrics']['n_images']} ảnh ("
          + ", ".join(f"{c} {acv['metrics']['per_condition'][c]['n_images']}" for c in CONDS) + ").",
          "- " + night_note(acv["metrics"]),
          "- Lớp có hỗ trợ nhỏ (†) làm IoU theo điều kiện nhiễu; mIoU theo điều kiện vẫn trung bình trên mọi lớp có TP+FP+FN > 0.",
          "- Mỗi cấu hình một seed cố định và một lần chạy; B0 và B1 tất định trên máy đã chạy, chưa đo trên GPU khác.",
          "- ACDC valid là validation của nhóm (tách từ ACDC train), không phải tập test.",
          "- Cityscapes val và ACDC valid là hai tập khác nhau (số ảnh, phân bố lớp, điều kiện); mức giảm ở mục 1 chỉ là hiệu hai số.",
          ""]
    return "\n".join(L)


# ---------------------------------------------------------------- git và dòng lệnh
def git_info(out_rel):
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout
    head = run("rev-parse", "HEAD").strip()
    dirty = []
    for line in run("status", "--short").splitlines():
        path = line[3:].strip().strip('"').replace("\\", "/")
        if path != out_rel:
            dirty.append(path)
    return {"head": head, "dirty": sorted(dirty)}


def command_line(args):
    parts = ["python -X utf8 scripts/analyze_findings.py"]
    for role in ROLES:
        v = getattr(args, role)
        if v:
            parts.append(f"--{role.replace('_', '-')} {Path(v).as_posix()}")
    parts.append(f"--out {Path(args.out).as_posix()}")
    for e in sorted(args.expect or [], key=lambda s: ROLES.index(s.split("=", 1)[0]) if s.split("=", 1)[0] in ROLES else 99):
        parts.append(f"--expect {e}")
    return " \\\n  ".join(parts)


def generate(paths, out_path, expects=(), git=None, command=""):
    """paths: {role: đường dẫn run}. Trả về (văn bản, bảng sha256, tóm tắt kiểm khớp)."""
    runs = {role: load_run(p, role) for role, p in paths.items() if p}
    for need in ("b0_acdc", "b0_cityscapes", "b1_momentum", "b1_pooled1", "b1_exact"):
        if need not in runs:
            raise SystemExit(f"thiếu run cho vai trò {need}")
    for e in expects:
        role, prefix = e.split("=", 1)
        if role not in runs:
            raise SystemExit(f"--expect {e}: vai trò {role} không có trong lệnh")
        if not runs[role]["sha256"].startswith(prefix):
            raise ExpectMismatch(f"sha256 của {role} ({runs[role]['name']}) = {runs[role]['sha256']} KHÔNG bắt đầu bằng {prefix}")
    n_blocks, n_vals, worst = 0, 0, 0.0
    for r in runs.values():
        b, v, w = check_run(r)
        n_blocks, n_vals, worst = n_blocks + b, n_vals + v, max(worst, w)
    summary = (f"{len(runs)} run, {n_blocks} khối (tổng hoặc điều kiện) × 19 lớp, {n_vals} giá trị đã kiểm "
               f"(IoU từng lớp, mIoU); sai lệch lớn nhất {worst:.3e} (ngưỡng {TOL}).")
    alt = None
    if "b0_cityscapes_alt" in runs:
        alt = bool(np.array_equal(runs["b0_cityscapes_alt"]["mats"]["total"], runs["b0_cityscapes"]["mats"]["total"]))
    gi = git or git_info(Path(out_path).as_posix())
    text = render(runs, gi, command, summary, alt)
    shas = [(role, runs[role]["name"], runs[role]["sha256"]) for role in ROLES if role in runs]
    return text, shas, summary


class ExpectMismatch(SystemExit):
    def __init__(self, msg):
        super().__init__(f"DỪNG (mã 2): {msg}")
        self.code = 2


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for role in ROLES:
        ap.add_argument("--" + role.replace("_", "-"), dest=role, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", action="append", default=[], help="ROLE=TIỀN_TỐ_SHA256 (lặp lại được)")
    a = ap.parse_args()
    paths = {role: getattr(a, role) for role in ROLES}
    text, shas, summary = generate(paths, a.out, a.expect, None, command_line(a))
    for role, name, sha in shas:
        print(f"{role:<18} {name}  sha256={sha}")
    print("kiểm khớp:", summary)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"ghi: {out.as_posix()} ({len(text.splitlines())} dòng)")


if __name__ == "__main__":
    main()
