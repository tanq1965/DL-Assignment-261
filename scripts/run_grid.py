"""Chạy lưới huấn luyện B2/B3 (configs/train_grid_b2b3.yaml).

  python -X utf8 scripts/run_grid.py                 # chạy (bỏ qua run đã xong, resume run dở)
  python -X utf8 scripts/run_grid.py --dry-run       # chỉ in kế hoạch và trạng thái từng run
  python -X utf8 scripts/run_grid.py --summarize     # tổng hợp mode full: trung bình ± độ lệch chuẩn (ddof=1) theo LR

mode full (mặc định): mỗi phương pháp LR x seed (12 lần chạy); runner chỉ chạy, KHÔNG chọn LR. Chọn LR để báo cáo ở
--summarize: trung bình best_valid_miou của các seed theo LR, chênh <= lr_tie thì chọn LR nhỏ hơn; thiếu run thì không chọn.
mode d025: pha 1 seed đầu ở mọi LR; pha 2 chọn LR theo mIoU valid của seed đó (cùng luật hoà) rồi chạy các seed còn lại.
Mỗi run có tên cố định (finetune.run_id) trong train_out_dir: final.json -> bỏ qua; last.pt -> resume; không có -> mới.
Khoá out_subdir của file lưới (nếu có): các run nằm ở train_out_dir/<out_subdir>/<run_id>, tách khỏi lưới khác.
Ba seed của một phương pháp phải chạy trên cùng một loại GPU (so theo tên GPU, trong cùng thư mục run).
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.engine import finetune as FT  # noqa: E402


def grid_runs(g, mode):
    """Danh sách (method, lr, seed) theo thứ tự cố định: phương pháp, rồi LR, rồi seed."""
    if mode == "full":
        return [(m, float(lr), int(s)) for m in g["methods"] for lr in g["lrs"] for s in g["seeds"]]
    if mode == "d025":
        return [(m, float(lr), int(g["seeds"][0])) for m in g["methods"] for lr in g["lrs"]]
    raise ValueError(f"mode không hỗ trợ: {mode!r}")


def grid_out_dir(train_out_dir, g):
    """Thư mục chứa run của lưới: theo khoá out_subdir của lưới (nếu có), cùng luật với train_head.out_root."""
    import train_head as TH
    return TH.out_root(train_out_dir, g.get("out_subdir"))


def choose_lr(results, tie=0.001):
    """results {lr: mIoU}. LR có mIoU cao nhất; các LR kém hơn mức tốt nhất không quá `tie` coi là hoà, chọn LR nhỏ nhất.
    LR có mIoU None hoặc không hữu hạn bị loại; không còn LR nào thì trả None."""
    finite = {lr: v for lr, v in results.items() if v is not None and math.isfinite(v)}
    if not finite:
        return None
    best = max(finite.values())
    return min(lr for lr, v in finite.items() if best - v <= tie)


def run_status(out_dir, rid):
    d = Path(out_dir) / rid
    if (d / "final.json").exists():
        return "done"
    if (d / "last.pt").exists():
        return "resume"
    return "new"


def _final(out_dir, rid):
    p = Path(out_dir) / rid / "final.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def phase2_runs(g, out_dir, method, log):
    """mode d025: khi seed đầu đã xong ở mọi LR, chọn LR theo best_valid_miou của seed đó và trả các run seed còn lại."""
    s0 = int(g["seeds"][0])
    res = {}
    for lr in g["lrs"]:
        f = _final(out_dir, FT.run_id(method, lr, s0))
        if f is None:
            log(f"{method}: chưa đủ run seed {s0} ở mọi LR, chưa chọn LR")
            return []
        res[float(lr)] = float(f["best_valid_miou"])
    lr = choose_lr(res, g.get("lr_tie", 0.001))
    if lr is None:
        log(f"{method}: mọi LR đều có mIoU không hữu hạn, không chọn LR")
        return []
    log(f"{method}: chọn LR={FT.format_lr(lr)} theo mIoU valid của seed {s0} "
        f"({', '.join(f'{FT.format_lr(k)}: {v:.6f}' for k, v in res.items())}; hoà trong {g.get('lr_tie', 0.001)} chọn LR nhỏ hơn)")
    return [(method, lr, int(s)) for s in g["seeds"][1:]]


def check_same_machine(out_dir, method, gpu_name):
    """Dừng nếu một run đã xong của cùng phương pháp chạy trên GPU khác tên (so theo tên GPU)."""
    for p in sorted(Path(out_dir).glob(f"{method}_*/final.json")):
        other = json.loads(p.read_text(encoding="utf-8")).get("gpu")
        if other != gpu_name:
            raise SystemExit(f"DỪNG: {p.parent.name} chạy trên GPU {other!r}, máy này là {gpu_name!r}; "
                             f"ba seed của {method} phải cùng một loại GPU")


def summarize(out_dir, method, lrs, seeds, tie):
    """Tổng hợp mode full: theo LR, trung bình và độ lệch chuẩn mẫu (ddof=1) của best_valid_miou qua các seed.
    Thiếu run nào thì liệt kê ở "missing" và không chọn LR (chosen_lr = None). LR có seed không hữu hạn: mean, std
    và giá trị đó trong "mious" là None (để output là JSON chuẩn), LR đó không được chọn."""
    per_lr, missing = {}, []
    for lr in lrs:
        mious = []
        for s in seeds:
            rid = FT.run_id(method, lr, s)
            f = _final(out_dir, rid)
            if f is None:
                missing.append(rid)
            else:
                mious.append(float(f["best_valid_miou"]))
        ok = all(math.isfinite(m) for m in mious)
        per_lr[float(lr)] = {"mious": [m if math.isfinite(m) else None for m in mious], "n": len(mious),
                             "mean": statistics.fmean(mious) if mious and ok else None,
                             "std": statistics.stdev(mious) if len(mious) >= 2 and ok else None}
    chosen = None if missing else choose_lr({lr: v["mean"] for lr, v in per_lr.items()}, tie)
    return {"method": method, "ddof": 1, "per_lr": per_lr, "missing": missing, "chosen_lr": chosen, "tie": tie}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    import train_head as TH
    from src.engine.config import load_config, load_paths
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=str(ROOT / "configs" / "train_grid_b2b3.yaml"))
    ap.add_argument("--mode", choices=["full", "d025"], default=None, help="mặc định lấy từ file lưới")
    ap.add_argument("--only", choices=list(FT.METHODS), default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    g = load_config(a.grid)
    mode = a.mode or g["mode"]
    paths = load_paths("local")
    if "train_out_dir" not in paths:
        raise SystemExit("DỪNG: configs/paths_local.yaml thiếu khoá train_out_dir (thư mục NGOÀI repo)")
    out_dir = grid_out_dir(paths["train_out_dir"], g)
    methods = [m for m in g["methods"] if a.only in (None, m)]
    if a.summarize:
        for m in methods:
            print(json.dumps(summarize(out_dir, m, g["lrs"], g["seeds"], g["lr_tie"]), ensure_ascii=False, indent=1))
        return
    gpu = TH.runtime_versions()["gpu"]
    runs = [r for r in grid_runs(g, mode) if r[0] in methods]
    print(f"mode={mode}; train_out_dir={out_dir}; GPU={gpu}; {len(runs)} run ở pha 1")
    for r in runs:
        print(f"  {FT.run_id(*r)}: {run_status(out_dir, FT.run_id(*r))}")
    if a.dry_run:
        return

    def do(method, lr, seed):
        rid = FT.run_id(method, lr, seed)
        if run_status(out_dir, rid) == "done":
            print(f"{rid}: đã xong, bỏ qua")
            return
        check_same_machine(out_dir, method, gpu)
        TH.run_training(ROOT / g["config"][method], lr=lr, seed=seed, out_subdir=g.get("out_subdir"))

    for r in runs:
        do(*r)
    if mode == "d025":
        for m in methods:
            for r in phase2_runs(g, out_dir, m, print):
                do(*r)


if __name__ == "__main__":
    main()
