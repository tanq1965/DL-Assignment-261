"""Huấn luyện B2 (affine của 54 BN) hoặc B3 (SegmentHead chính), backbone đóng băng. Xem src/engine/finetune.py và
configs/train_b2.yaml, configs/train_b3.yaml.

  python -X utf8 scripts/train_head.py --config configs/train_b2.yaml --lr 1e-3 --seed 0   # một lần chạy (resume nếu dở)
  python -X utf8 scripts/train_head.py --config configs/train_b3.yaml --overfit-one-batch  # kiểm overfit một batch (ngưỡng ghi trước)
  python -X utf8 scripts/train_head.py --config configs/train_b2.yaml --max-steps 50       # đo giây/bước, bộ nhớ

Trạng thái bền của mỗi lần chạy (last.pt, best_params.pt, final.json, eval_eNN.json) ở train_out_dir/<run_id>/, hoặc
train_out_dir/<out_subdir>/<run_id>/ khi dùng --out-subdir (NGOÀI
repo, khoá train_out_dir trong configs/paths_local.yaml). Mỗi lần gọi có thêm log runs/<tên>_<thời gian>/ như eval_model.py.
Chỉ dùng splits/acdc_train.txt và splits/acdc_valid.txt; guard tập test của ACDCDataset giữ nguyên (allow_test=False).
"""
import argparse
import platform
import random
import sys
import time
from pathlib import Path

import cv2
import numpy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.acdc_dataset import ACDCDataset, make_loader  # noqa: E402
from src.engine import finetune as FT  # noqa: E402
from src.engine.runtime import cuda_usable  # noqa: E402


def build_dataset(root, list_path, data_cfg, mode, seed):
    """ACDCDataset với guard tập test bật (allow_test=False). Thiếu dữ liệu thì dừng với thông báo rõ."""
    root = Path(root)
    if not root.is_dir():
        raise SystemExit(f"DỪNG: thiếu dữ liệu: acdc_trainval_root={root} không tồn tại (configs/paths_local.yaml); "
                         "giải nén acdc_trainval_dev.zip vào đó (README mục 3)")
    ds = ACDCDataset(root, list_path, data_cfg, mode, seed=seed)
    if not ds.rgb_paths:
        raise SystemExit(f"DỪNG: danh sách {list_path} rỗng")
    first = root / ds.rgb_paths[0]
    if not first.is_file():
        raise SystemExit(f"DỪNG: thiếu dữ liệu: không thấy {first} trong acdc_trainval_root={root}")
    return ds


def runtime_versions():
    """Phiên bản nạp lúc chạy và GPU (không ghi tên máy)."""
    v = {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
         "torch_cuda": torch.version.cuda, "numpy": numpy.__version__, "cv2": cv2.__version__}
    if cuda_usable():
        p = torch.cuda.get_device_properties(0)
        v.update(gpu=torch.cuda.get_device_name(0), vram_gib=round(p.total_memory / 2**30, 2))
    else:
        v.update(gpu="cpu", vram_gib=None)
    return v


def out_root(train_out_dir, out_subdir=None):
    """Thư mục chứa các run: train_out_dir, hoặc train_out_dir/out_subdir. out_subdir phải là MỘT tên thư mục con
    (không rỗng, không ".", "..", không có dấu phân cách đường dẫn hay ":", không tuyệt đối); sai thì ValueError.
    Chỉ tính đường dẫn, không tạo thư mục."""
    base = Path(train_out_dir)
    if out_subdir is None:
        return base
    s = out_subdir
    if (not isinstance(s, str) or s in ("", ".", "..") or "/" in s or "\\" in s or ":" in s or Path(s).is_absolute()):
        raise ValueError(f"out_subdir không hợp lệ: {out_subdir!r} (cần một tên thư mục con, ví dụ 'e20')")
    return base / s


def run_dir_for(train_out_dir, method, lr, seed, out_subdir=None):
    """Thư mục trạng thái của một lần chạy: out_root(...)/<run_id>."""
    return out_root(train_out_dir, out_subdir) / FT.run_id(method, lr, seed)


def overfit_batch_indices(n_images, batch_size, seed):
    return sorted(random.Random(seed).sample(range(n_images), batch_size))


# ---------------------------------------------------------------- dựng chung
def _setup(config_path, lr, seed, name_fn):
    from _common import load_config, setup_utf8, start_run
    from src.engine.runtime import require_device, setup_runtime, sha256_file
    from src.engine.seed import set_seed
    from src.models.build import load_eval_model
    setup_utf8()
    ac = load_config(config_path)
    cfg = load_config(ROOT / "configs" / "base.yaml")
    lr = float(ac["lr"] if lr is None else lr)
    seed = int(ac["seed"] if seed is None else seed)
    set_seed(seed)
    lg, paths = start_run(name_fn(ac, lr, seed), config_path, seed, extra_configs=[ROOT / "configs" / "base.yaml"])
    rv = runtime_versions()
    lg.log(f"phiên bản nạp lúc chạy: {rv}")
    lg.log(f"phương pháp={ac['method']} lr={lr} seed={seed} batch={ac['batch_size']} num_workers={ac['num_workers']} "
           f"epochs={ac['epochs']} eval_epochs={ac['eval_epochs']} dtype={ac['dtype']}")
    setup_runtime(cfg["runtime"]["deterministic"], log=lg.log)
    dev = require_device(ac["device"])
    ckpt = ROOT / paths["pretrained_ckpt"]
    lg.log(f"checkpoint={paths['pretrained_ckpt']} sha256={sha256_file(ckpt)}")
    net = load_eval_model(ckpt, cfg["num_classes"], cfg["model"]["head_mid_chan"]).to(dev)
    return ac, cfg, lg, paths, dev, net, lr, seed, rv


def _train_ds(ac, cfg, paths, seed):
    ds = build_dataset(paths["acdc_trainval_root"], ROOT / ac["train_list"], cfg["data"], "train", seed)
    if len(ds) != ac["expected_n_train"]:
        raise SystemExit(f"DỪNG: {len(ds)} ảnh train != {ac['expected_n_train']}")
    return ds


def _guard(cfg, dev, lg):
    from src.engine.runtime import VramGuard
    return VramGuard.from_config(cfg["runtime"], log=lg.log) if dev == "cuda" else None


# ---------------------------------------------------------------- huấn luyện một lần chạy
def run_training(config_path, lr=None, seed=None, stop_after_epoch=None, out_subdir=None):
    import eval_model as EM
    from src.data.acdc_listing import CONDITIONS
    from src.engine.metrics import ConfusionMatrix
    from src.engine.predict import resolve_eval_size
    ac, cfg, lg, paths, dev, net, lr, seed, rv = _setup(
        config_path, lr, seed, lambda c, l, s: f"train_{FT.run_id(c['method'], l, s)}")
    method = ac["method"]
    if "train_out_dir" not in paths:
        raise SystemExit("DỪNG: configs/paths_local.yaml thiếu khoá train_out_dir (thư mục NGOÀI repo)")
    run_dir = run_dir_for(paths["train_out_dir"], method, lr, seed, out_subdir)
    lg.log(f"run_dir={run_dir}")
    train_ds = _train_ds(ac, cfg, paths, seed)
    valid_ds = build_dataset(paths["acdc_trainval_root"], ROOT / ac["valid_list"], cfg["data"], "eval", cfg["seed"])
    if len(valid_ds) != ac["expected_n_valid"]:
        raise SystemExit(f"DỪNG: {len(valid_ds)} ảnh valid != {ac['expected_n_valid']}")
    input_size = resolve_eval_size(cfg["data"]["eval_size"])
    guard = _guard(cfg, dev, lg)

    def evaluate(model, epoch):
        """Cùng đường đánh giá với eval_model.py (native, batch 1, predict_labels, ConfusionMatrix)."""
        import json
        model.eval()
        n, ign = cfg["num_classes"], cfg["ignore_label"]
        cm, cms = ConfusionMatrix(n, ign), {c: ConfusionMatrix(n, ign) for c in CONDITIONS}
        dl = make_loader(valid_ds, 1, False, cfg["seed"], num_workers=cfg["data"]["num_workers"])
        r = EM.evaluate_acdc_loop(model, valid_ds, dl, cfg, input_size, dev, cm, cms, guard=guard)
        tot, per = EM.summarize_cm(cm), {c: EM.summarize_cm(cms[c]) for c in CONDITIONS}
        rec = {"epoch": epoch, "miou": tot["miou"], "pixel_acc": tot["pixel_acc"], "n_classes_in_mean": tot["n_classes_in_mean"],
               "per_condition": {c: {"miou": per[c]["miou"], "pixel_acc": per[c]["pixel_acc"]} for c in CONDITIONS},
               "eval_sec": r["total_sec"], "confusion_matrix": cm.mat.tolist()}
        (run_dir / f"eval_e{epoch:02d}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        lg.log(f"eval epoch {epoch}: mIoU={tot['miou']*100:.2f} " +
               " ".join(f"{c}={per[c]['miou']*100:.2f}" for c in CONDITIONS) + f" ({r['total_sec']:.1f}s)")
        return tot["miou"]

    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    final = FT.train_loop(net, method, train_ds, run_dir, evaluate, lr=lr, seed=seed, epochs=ac["epochs"],
                          eval_epochs=ac["eval_epochs"], batch_size=ac["batch_size"], num_workers=ac["num_workers"],
                          ignore_label=cfg["ignore_label"], device=dev, gpu=rv["gpu"], runtime_versions=rv,
                          stop_after_epoch=stop_after_epoch, log=lg.log)
    mem = {}
    if dev == "cuda":
        mem = {"max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    lg.log(f"thời gian lần gọi này={time.perf_counter() - t0:.1f}s; {mem}")
    lg.save_metrics({"run_id": run_dir.name, "run_dir": str(run_dir), "final": final, "session_sec": time.perf_counter() - t0, **mem})
    return final


# ---------------------------------------------------------------- kiểm overfit một batch (ngưỡng ghi trước)
def run_overfit(config_path, lr=None, seed=None):
    ac, cfg, lg, paths, dev, net, lr, seed, rv = _setup(config_path, lr, seed, lambda c, l, s: f"overfit_{c['method']}")
    method, oc = ac["method"], ac["overfit"]
    if oc["loss_ratio_max"] != FT.OVERFIT_RATIO_MAX[method]:
        raise SystemExit(f"DỪNG: overfit.loss_ratio_max={oc['loss_ratio_max']} khác thiết kế {FT.OVERFIT_RATIO_MAX[method]}")
    ds = _train_ds(ac, cfg, paths, seed)
    idx = overfit_batch_indices(len(ds), oc["batch_size"], seed)
    items = [ds[i] for i in idx]                                     # lấy MỘT lần rồi giữ nguyên
    x = torch.stack([it[0] for it in items]).to(dev)
    y = torch.stack([it[1] for it in items]).to(dev)
    lg.log(f"batch cố định: {[Path(ds.rgb_paths[i]).name for i in idx]}; x={tuple(x.shape)} y={tuple(y.shape)}")
    FT.select_trainable(net, method)
    opt = FT.make_optimizer(net, method, oc["lr"])
    modes = FT.set_modes(net, method)
    lg.log(f"chế độ: {modes}; tham số train={sum(p.numel() for p in net.parameters() if p.requires_grad)}")
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    losses, t0 = [], time.perf_counter()
    for k in range(oc["steps"]):
        losses.append(FT.train_step(net, method, opt, x, y, cfg["ignore_label"]))
        if k % 25 == 0 or k == oc["steps"] - 1:
            lg.log(f"bước {k + 1}/{oc['steps']} loss={losses[-1]:.4f}")
    sec = time.perf_counter() - t0
    ok = FT.overfit_verdict(method, losses[0], losses[-1])
    lg.log(f"loss đầu={losses[0]:.4f} loss cuối={losses[-1]:.4f} tỉ lệ={losses[-1] / losses[0]:.4f} "
           f"(ngưỡng {oc['loss_ratio_max']}, không NaN) -> {'ĐẠT' if ok else 'KHÔNG ĐẠT'}; {sec:.1f}s")
    mem = {}
    if dev == "cuda":
        mem = {"max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    lg.save_metrics({"method": method, "lr": oc["lr"], "seed": seed, "steps": oc["steps"], "loss_first": losses[0],
                     "loss_last": losses[-1], "ratio": losses[-1] / losses[0], "threshold": oc["loss_ratio_max"],
                     "passed": ok, "losses": losses, "sec": sec, "modes": modes, "gpu": rv["gpu"], **mem})
    return ok


# ---------------------------------------------------------------- đo giây/bước và bộ nhớ
def run_measure(config_path, max_steps, lr=None, seed=None):
    ac, cfg, lg, paths, dev, net, lr, seed, rv = _setup(
        config_path, lr, seed, lambda c, l, s: f"measure_train_{c['method']}")
    method = ac["method"]
    ds = _train_ds(ac, cfg, paths, seed)
    FT.select_trainable(net, method)
    opt = FT.make_optimizer(net, method, lr)
    modes = FT.set_modes(net, method)
    guard = _guard(cfg, dev, lg)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(FT.epoch_seed(seed, 1))
    it = iter(FT.epoch_loader(ds, ac["batch_size"], seed, 1, ac["num_workers"]))
    t_data, t_model = [], []
    for k in range(max_steps):
        t0 = time.perf_counter()
        x, y = next(it)
        t1 = time.perf_counter()
        x, y = x.to(dev), y.to(dev)
        FT.train_step(net, method, opt, x, y, cfg["ignore_label"])
        if dev == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        t_data.append(t1 - t0)
        t_model.append(t2 - t1)
        if guard:
            guard.check(k + 1)
    warm = min(5, max_steps - 1)

    def mean(v):
        return sum(v) / len(v) if v else float("nan")
    res = {"method": method, "lr": lr, "seed": seed, "steps": max_steps, "batch_size": ac["batch_size"],
           "num_workers": ac["num_workers"], "crop": cfg["data"]["crop_size"], "dtype": ac["dtype"], "gpu": rv["gpu"],
           "modes": modes, "warmup_excluded": warm,
           "data_sec_per_step": mean(t_data[warm:]), "model_sec_per_step": mean(t_model[warm:]),
           "total_sec_per_step": mean([a + b for a, b in zip(t_data[warm:], t_model[warm:])]),
           "data_sec_first_steps": t_data[:warm], "model_sec_first_steps": t_model[:warm],
           "steps_per_epoch": FT.steps_per_epoch(len(ds), ac["batch_size"])}
    if dev == "cuda":
        res.update(max_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                   max_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    lg.log(f"đo {max_steps} bước (bỏ {warm} bước đầu): dữ liệu={res['data_sec_per_step']:.3f}s/bước, "
           f"mô hình={res['model_sec_per_step']:.3f}s/bước, tổng={res['total_sec_per_step']:.3f}s/bước; "
           f"max_allocated={res.get('max_allocated_gib')} max_reserved={res.get('max_reserved_gib')} GiB")
    lg.save_metrics(res)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--overfit-one-batch", action="store_true")
    g.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--stop-after-epoch", type=int, default=None, help="dừng sau epoch này (kiểm resume)")
    ap.add_argument("--out-subdir", default=None, help="thư mục con trong train_out_dir cho lần huấn luyện (không dùng cho đo/overfit)")
    a = ap.parse_args()
    if a.overfit_one_batch:
        raise SystemExit(0 if run_overfit(a.config, a.lr, a.seed) else 4)
    if a.max_steps is not None:
        run_measure(a.config, a.max_steps, a.lr, a.seed)
        return
    run_training(a.config, a.lr, a.seed, a.stop_after_epoch, out_subdir=a.out_subdir)


if __name__ == "__main__":
    main()
