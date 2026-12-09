"""Tổng hợp kết quả B1/B2/B3 thành JSON + bảng markdown (chỉ ĐỌC file, không chạy mô hình, không mở dữ liệu ảnh).

  python -X utf8 scripts/summarize_b1b2b3.py --out-json results_b1b2b3.json --out-md tables_b1b2b3.md

Nguồn:
- B0 (checkpoint gốc): runs/eval_b0_acdc_valid_20261128_134751 và runs/eval_b0_cityscapes_20261128_134931 (metrics.json của
  scripts/eval_model.py, đọc bằng read_b0); trên test không có dòng B0 (A không chạy B0 trên test).
- <runs-dir>/{valid,test406,testclean267,cityscapes}_<id>_<ts>/metrics.json (eval_p1; mặc định ../wt_final/runs). Loại tập
  suy từ TÊN thư mục vì metrics.json của eval_p1 luôn ghi dataset=acdc_valid. Mỗi (tập, id) phải có tối đa một thư mục.
- <train-out>/<out_subdir>/<run_id>/final.json (lưới dò LR; tính bằng run_grid.summarize, không chép logic) và log
  <main-runs>/train_<id>_*/log.txt (dòng "thời gian lần gọi này").
LR của B2/B3 lấy từ chosen_lr của lưới 20 epoch (luật hoà của run_grid). Id: B1 = b1_adabn_exact; B2/B3 = run_id ba seed.
Mean ± std: std mẫu (ddof=1) qua seed. Trong JSON mọi số là số đọc từ file (không làm tròn); bảng markdown in theo % với 2
chữ số. Không ghi đè file đầu ra.
"""
import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_grid as RG  # noqa: E402
from src.engine import finetune as FT  # noqa: E402
from src.engine.config import load_config, load_paths  # noqa: E402

DATASETS = ("valid", "test406", "testclean267", "cityscapes")
LABELS = {"valid": "ACDC valid (tách từ ACDC train; dùng chọn LR và checkpoint)",
          "test406": "ACDC val chính thức 406 ảnh (TẬP TEST)",
          "testclean267": "ACDC test-clean 267 ảnh (TẬP TEST)",
          "cityscapes": "Cityscapes val (điều kiện bình thường)"}
B0_ID = "b0_original"
B0_NO_TEST = "A không chạy B0 trên test"
METHOD_NAMES = {"b0": "B0 (checkpoint gốc)", "b1": "B1 (AdaBN exact)", "b2": "B2 (BN affine)", "b3": "B3 (decoder-only)"}
TS_RE = r"_\d{8}_\d{6}$"
CALL_RE = re.compile(r"thời gian lần gọi này=([0-9.]+)s")


def _posix(p):
    return Path(p).as_posix()


def find_run(runs_dir, dataset, rid):
    """Đường dẫn metrics.json của run `<dataset>_<rid>_<yyyymmdd_hhmmss>`; None nếu chưa có; ValueError nếu có nhiều."""
    pat = re.compile("^" + re.escape(f"{dataset}_{rid}") + TS_RE[:-1] + "$")
    found = sorted(d for d in Path(runs_dir).glob(f"{dataset}_{rid}_*") if d.is_dir() and pat.match(d.name))
    found = [d for d in found if (d / "metrics.json").exists()]
    if len(found) > 1:
        raise ValueError(f"{dataset}_{rid}: có {len(found)} thư mục kết quả ({', '.join(d.name for d in found)}); cần đúng 1")
    return found[0] / "metrics.json" if found else None


def aggregate(values):
    """{"values", "mean", "std"}: mean/std (ddof=1) của các giá trị; thiếu hoặc None thì mean = None; một giá trị thì std = None."""
    vals = list(values)
    ok = bool(vals) and all(v is not None and math.isfinite(v) for v in vals)
    return {"values": vals, "mean": statistics.fmean(vals) if ok else None,
            "std": statistics.stdev(vals) if ok and len(vals) >= 2 else None}


def _read_run(path):
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    pc = m.get("per_condition")
    return {"path": _posix(path), "n_images": m["n_images"], "miou": m["miou"], "pixel_acc": m["pixel_acc"],
            "iou": dict(m["iou"]), "per_condition": {c: v["miou"] for c, v in pc.items()} if pc else None,
            "total_sec": m.get("total_sec"), "allow_test": m.get("allow_test")}


def read_b0(path, dataset):
    """metrics.json của scripts/eval_model.py cho checkpoint gốc (B0). Cùng khoá miou/iou/pixel_acc/per_condition với eval_p1
    (khoá phụ như miou_plus1 bị bỏ qua; số lấy từ `miou`). ValueError nếu sai tập hoặc mô hình không phải checkpoint gốc
    (có bn_stats hoặc tham số tinh chỉnh)."""
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    if m.get("dataset") != dataset:
        raise ValueError(f"{path}: dataset={m.get('dataset')!r}, cần {dataset!r}")
    if m.get("bn_stats") is not None or (m.get("model") or {}).get("finetuned_params"):
        raise ValueError(f"{path}: không phải checkpoint gốc (có bn_stats hoặc finetuned_params)")
    return _read_run(path)


def dataset_summary(runs_dir, dataset, groups, fixed=None, notes=None):
    """groups: {method: [id, ...]}. fixed {id: run dict | None}: run đã đọc sẵn (B0) thay vì tìm trong runs_dir;
    notes {id: chữ}: id không có run mà chủ ý (không tính là thiếu). Trả {"runs", "groups", "missing", "notes"}."""
    fixed, notes = fixed or {}, notes or {}
    runs, missing = {}, []
    for ids in groups.values():
        for rid in ids:
            if rid in fixed:
                runs[rid] = fixed[rid]
            else:
                p = find_run(runs_dir, dataset, rid)
                runs[rid] = _read_run(p) if p else None
            if runs[rid] is None and rid not in notes:
                missing.append(rid)
    out = {}
    for method, ids in groups.items():
        rs = [runs[i] for i in ids]
        have = [r for r in rs if r is not None]
        full = len(have) == len(rs)

        def col(f):
            return aggregate([f(r) for r in rs] if full else [None])

        classes = list(have[0]["iou"]) if have else []
        conds = list(have[0]["per_condition"]) if have and have[0]["per_condition"] else []
        out[method] = {"ids": list(ids), "miou": col(lambda r: r["miou"]), "pixel_acc": col(lambda r: r["pixel_acc"]),
                       "per_condition": {c: col(lambda r, c=c: r["per_condition"][c]) for c in conds},
                       "iou": {k: col(lambda r, k=k: r["iou"][k]) for k in classes}}
    return {"dataset": dataset, "runs": runs, "groups": out, "missing": missing, "notes": dict(notes)}


def lr_selection(train_out, grid_path):
    """Lưới dò LR: per-LR mean/std qua seed từ run_grid.summarize (không tính lại), thêm LR tốt nhất, chênh và nguồn."""
    g = load_config(grid_path)
    out_dir = RG.grid_out_dir(train_out, g)
    res = {}
    for m in g["methods"]:
        s = RG.summarize(out_dir, m, g["lrs"], g["seeds"], g["lr_tie"])
        means = {lr: v["mean"] for lr, v in s["per_lr"].items() if v["mean"] is not None}
        best = max(means, key=means.get) if means else None
        chosen = s["chosen_lr"]
        s["best_lr"] = best
        s["tie_used"] = chosen is not None and chosen != best
        s["gap_best_minus_chosen"] = means[best] - means[chosen] if chosen is not None and best is not None else None
        s["epochs_grid"] = _grid_epochs(g, m)
        s["sources"] = {lr: [_posix(Path(out_dir) / FT.run_id(m, lr, sd) / "final.json") for sd in g["seeds"]] for lr in g["lrs"]}
        res[m] = s
    return res


def _grid_epochs(g, method):
    try:
        return load_config(ROOT / g["config"][method]).get("epochs")
    except Exception:  # noqa: BLE001  (thiếu config thì bỏ trống, không bịa)
        return None


def training_budget(out_dir, main_runs, ids):
    """Mỗi id: steps/epochs/batch/GPU từ final.json; thời gian từ dòng "thời gian lần gọi này" trong log train_<id>_*
    có run_dir=<...>/<tên thư mục out_dir>/<id> (log của lưới khác bị bỏ). Resume thì cộng các lần gọi."""
    out_dir, res = Path(out_dir), {}
    sub = re.escape(out_dir.name)
    for rid in ids:
        p = out_dir / rid / "final.json"
        f = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        logs, calls = [], []
        for lp in sorted(Path(main_runs).glob(f"train_{rid}_*/log.txt")):
            txt = lp.read_text(encoding="utf-8")
            if re.search(rf"run_dir=.*[\\/]{sub}[\\/]{re.escape(rid)}\s*$", txt, re.MULTILINE):
                logs.append(_posix(lp))
                calls += [float(x) for x in CALL_RE.findall(txt)]
        res[rid] = {"final_json": _posix(p) if p.exists() else None, "steps": f.get("steps"), "epochs": f.get("epochs"),
                    "batch_size": f.get("batch_size"), "gpu": f.get("gpu"), "log": logs[0] if logs else None,
                    "logs": logs, "call_secs": calls, "total_sec": sum(calls) if calls else None}
    return res


# ------------------------------------------------------------------ markdown
def _pct(x):
    return "—" if x is None else f"{100 * x:.2f}"


def _cell(agg):
    if agg is None or agg["mean"] is None:
        return "—"
    return _pct(agg["mean"]) if agg["std"] is None and len(agg["values"]) == 1 else f"{_pct(agg['mean'])} ± {_pct(agg['std'])}"


def render_dataset(ds, key):
    runs, groups = ds["runs"], ds["groups"]
    have = [r for r in runs.values() if r]
    conds = list(next((r["per_condition"] for r in have if r["per_condition"]), None) or [])
    n = have[0]["n_images"] if have else "?"
    head = ["Mô hình", "mIoU"] + conds + ["pixel_acc", "Nguồn (metrics.json)"]
    lines = [f"### {LABELS[key]}; {n} ảnh", "", "Đơn vị %. Dòng \"trung bình\" = mean ± std (ddof=1) của các dòng seed liền trên.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for method, g in groups.items():
        for rid in g["ids"]:
            r = runs[rid]
            if r is None:
                cells = [rid] + ["—"] * (len(head) - 2) + [ds.get("notes", {}).get(rid, "CHƯA CÓ")]
            else:
                pc = [_pct(r["per_condition"][c]) if r["per_condition"] else "—" for c in conds]
                cells = [rid, _pct(r["miou"])] + pc + [_pct(r["pixel_acc"]), r["path"]]
            lines.append("| " + " | ".join(cells) + " |")
        if len(g["ids"]) > 1:
            pc = [_cell(g["per_condition"].get(c)) for c in conds]
            cells = [f"**{METHOD_NAMES[method]} trung bình**", _cell(g["miou"])] + pc + [
                _cell(g["pixel_acc"]), f"trung bình của {len(g['ids'])} dòng trên"]
            lines.append("| " + " | ".join(cells) + " |")
    classes = next((list(g["iou"]) for g in groups.values() if g["iou"]), [])
    lines += ["", f"IoU theo lớp ({LABELS[key].split(' (')[0]}), đơn vị %; B2/B3 là mean ± std qua seed.", "",
              "| Lớp | " + " | ".join(METHOD_NAMES[m] for m in groups) + " |", "|" + "---|" * (len(groups) + 1)]
    for c in classes:
        lines.append(f"| {c} | " + " | ".join(_cell(g["iou"].get(c)) for g in groups.values()) + " |")
    srcs = [runs[i]["path"] for g in groups.values() for i in g["ids"] if runs[i]]
    lines += ["", "Nguồn bảng IoU: " + "; ".join(srcs) if srcs else "Nguồn bảng IoU: (chưa có run nào)", ""]
    return "\n".join(lines)


def render_lr(sel, title):
    lines = [f"### {title}", ""]
    for m, s in sel.items():
        lrs = list(s["per_lr"])
        lines += [f"**{METHOD_NAMES.get(m, m)}** ({s['epochs_grid']} epoch; n=3 seed; đơn vị %)", "",
                  "| LR | mean ± std | từng seed | chọn | nguồn (final.json) |", "|---|---|---|---|---|"]
        for lr in lrs:
            v = s["per_lr"][lr]
            tag = "CHỌN" if s["chosen_lr"] == lr else ""
            lines.append(f"| {FT.format_lr(lr)} | {_cell(aggregate(v['mious']))} | {', '.join(_pct(x) for x in v['mious'])} | {tag} | "
                         + ", ".join(s["sources"][lr]) + " |")
        if s["chosen_lr"] is None:
            lines += ["", f"Chưa chọn được LR (thiếu run: {', '.join(s['missing'])})."]
        elif s["tie_used"]:
            lines += ["", f"LR có mean cao nhất là {FT.format_lr(s['best_lr'])}; chênh so với LR chọn "
                      f"{FT.format_lr(s['chosen_lr'])} là {_pct(s['gap_best_minus_chosen'])} điểm % (≤ {_pct(s['tie'])}), "
                      "nên theo quy tắc hoà chọn LR nhỏ nhất trong nhóm hoà."]
        else:
            lines += ["", f"LR chọn {FT.format_lr(s['chosen_lr'])} là LR có mean cao nhất."]
        lines.append("")
    return "\n".join(lines)


def render_budget(budget):
    lines = ["| Run | epoch | bước | batch | GPU | thời gian (s) | các lần gọi (s) | nguồn |", "|---|---|---|---|---|---|---|---|"]
    for rid, b in budget.items():
        tot = "—" if b["total_sec"] is None else f"{b['total_sec']:.1f}"
        calls = ", ".join(f"{c:.1f}" for c in b["call_secs"]) or "—"
        lines.append(f"| {rid} | {b['epochs']} | {b['steps']} | {b['batch_size']} | {b['gpu']} | {tot} | {calls} | "
                     f"{b['log'] or 'KHÔNG CÓ LOG'}; {b['final_json']} |")
    return "\n".join(lines) + "\n"


def render_all(summary):
    parts = ["## Kết quả B1/B2/B3 theo tập", ""]
    parts += [render_dataset(summary["datasets"][d], d) for d in DATASETS]
    parts += ["## Chọn LR (acdc_valid)", "", render_lr(summary["lr_e20"], "Lưới 20 epoch"),
              render_lr(summary["lr_e16"], "Lưới 16 epoch"),
              "## Thời gian huấn luyện 6 run chính", "", render_budget(summary["budget"])]
    return "\n".join(parts)


def build_summary(runs_dir, train_out, main_runs, grid_e20, grid_e16, b0_valid, b0_cityscapes):
    e20, e16 = lr_selection(train_out, grid_e20), lr_selection(train_out, grid_e16)
    g20 = load_config(grid_e20)
    ids = {"b0": [B0_ID], "b1": ["b1_adabn_exact"]}
    for m in ("b2", "b3"):
        lr = e20[m]["chosen_lr"]
        if lr is None:
            raise SystemExit(f"DỪNG: lưới 20 epoch chưa chọn được LR cho {m} (thiếu run: {e20[m]['missing']})")
        ids[m] = [FT.run_id(m, lr, s) for s in g20["seeds"]]
    b0_src = {"valid": (b0_valid, "acdc_valid"), "cityscapes": (b0_cityscapes, "cityscapes_val")}
    datasets = {}
    for d in DATASETS:
        if d in b0_src:
            path, name = b0_src[d]
            p = Path(path) / "metrics.json"
            fixed = {B0_ID: read_b0(p, name) if p.exists() else None}
            datasets[d] = dataset_summary(runs_dir, d, ids, fixed=fixed)
        else:
            datasets[d] = dataset_summary(runs_dir, d, ids, fixed={B0_ID: None}, notes={B0_ID: B0_NO_TEST})
    out_dir = RG.grid_out_dir(train_out, g20)
    return {"ids": ids, "datasets": datasets, "lr_e20": e20, "lr_e16": e16,
            "budget": training_budget(out_dir, main_runs, ids["b2"] + ids["b3"])}


def _write_new(path, text):
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"từ chối ghi đè {p}")
    p.write_text(text, encoding="utf-8", newline="\n")


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(ROOT.parent / "wt_final" / "runs"))
    ap.add_argument("--train-out", default=None, help="mặc định: train_out_dir trong configs/paths_local.yaml")
    ap.add_argument("--main-runs", default=str(ROOT / "runs"))
    ap.add_argument("--grid-e20", default=str(ROOT / "configs" / "train_grid_b2b3_e20_lr.yaml"))
    ap.add_argument("--grid-e16", default=str(ROOT / "configs" / "train_grid_b2b3.yaml"))
    ap.add_argument("--b0-valid", default=None, help="thư mục run B0 trên acdc_valid (mặc định <main-runs>/eval_b0_acdc_valid_20261128_134751)")
    ap.add_argument("--b0-cityscapes", default=None, help="thư mục run B0 trên Cityscapes (mặc định <main-runs>/eval_b0_cityscapes_20261128_134931)")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    a = ap.parse_args(argv)
    for p in (a.out_json, a.out_md):
        if Path(p).exists():
            raise FileExistsError(f"từ chối ghi đè {p}")
    train_out = a.train_out or load_paths("local")["train_out_dir"]
    b0v = a.b0_valid or Path(a.main_runs) / "eval_b0_acdc_valid_20261128_134751"
    b0c = a.b0_cityscapes or Path(a.main_runs) / "eval_b0_cityscapes_20261128_134931"
    summary = build_summary(a.runs_dir, train_out, a.main_runs, a.grid_e20, a.grid_e16, b0v, b0c)
    _write_new(a.out_json, json.dumps(summary, ensure_ascii=False, indent=1, default=str) + "\n")
    _write_new(a.out_md, render_all(summary))
    print(f"đã ghi {a.out_json} và {a.out_md}")
    for d in DATASETS:
        miss = summary["datasets"][d]["missing"]
        if miss:
            print(f"CẢNH BÁO: {d} thiếu run: {', '.join(miss)}")


if __name__ == "__main__":
    main()
