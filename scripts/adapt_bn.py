"""Thích nghi BN (AdaBN) trên acdc_train.txt, không nhãn, MỘT lượt. Xem src/engine/adabn.py và configs/adapt_bn.yaml.

  python -X utf8 scripts/adapt_bn.py --method momentum                      # sinh B1 chính (momentum) VÀ độ nhạy (pooled1)
  python -X utf8 scripts/adapt_bn.py --method momentum --check-determinism  # S3, không ghi bn_stats
Lưu runs/bn_stats/b1_adabn_momentum/bn_stats.pt và runs/bn_stats/b1_adabn_pooled1/bn_stats.pt (62 BN; 8 BN aux =
checkpoint). Từ chối ghi đè. Phương pháp lặp điểm bất động KHÔNG có ở đây (không hội tụ trong thử nghiệm sơ bộ).
"""
import argparse
import time
from pathlib import Path

import torch

from _common import ROOT, load_config, setup_utf8, start_run
from src.data.acdc_dataset import make_loader
from src.data.acdc_unlabeled import ACDCUnlabeled
from src.engine import adabn as A
from src.engine.predict import resolve_eval_size
from src.engine.runtime import VramGuard, setup_runtime, sha256_file
from src.engine.seed import set_seed
from src.engine.sysinfo import env_lines
from src.models.build import load_eval_model


def read_list(p):
    return [l.strip() for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def run_one(ac, cfg, ds, net, dev, guard, log, input_size):
    prepare = A.make_prepare(dev, input_size, cfg["data"]["eval_round_divisor"], cfg["data"]["align_corners"])
    batches = make_loader(ds, ac["batch_size"], False, cfg["seed"], num_workers=ac["num_workers"])
    return A.adapt_momentum_pooled1(net, batches, prepare, guard, log)


def main():
    setup_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "adapt_bn.yaml"))
    ap.add_argument("--method", required=True, choices=["momentum"])
    ap.add_argument("--check-determinism", action="store_true")
    a = ap.parse_args()
    ac = load_config(a.config)
    base_path = ROOT / "configs" / "base.yaml"
    cfg = load_config(base_path)
    set_seed(cfg["seed"])
    name = f"{ac['name']}_{a.method}" + ("_determinism" if a.check_determinism else "")
    lg, paths = start_run(name, a.config, cfg["seed"], extra_configs=[base_path])
    for l in env_lines():
        lg.log(l)
    setup_runtime(cfg["runtime"]["deterministic"], log=lg.log)
    dev = ac["device"]
    assert dev != "cuda" or torch.cuda.is_available()

    # S4: acdc_train không giao acdc_valid; dữ liệu là train, không phải val/test
    tr, va = set(read_list(ROOT / ac["list"])), set(read_list(ROOT / "splits" / "acdc_valid.txt"))
    assert not tr & va, "acdc_train giao acdc_valid"
    assert not any({"val", "test"} & set(p.split("/")) for p in tr), "list có phần tử val/test"
    lg.log(f"S4: {len(tr)} ảnh train, {len(va)} ảnh valid, giao = 0")

    ckpt = ROOT / paths["pretrained_ckpt"]
    sha = sha256_file(ckpt)
    lg.log(f"checkpoint={paths['pretrained_ckpt']} sha256={sha}")
    net = load_eval_model(ckpt, cfg["num_classes"], cfg["model"]["head_mid_chan"]).to(dev)
    names = A.forward_bn_names(net)
    total_bn = len(A.bn_modules(net))
    lg.log(f"BN tổng={total_bn}, trên đường forward (eval)={len(names)}")
    assert total_bn == ac["expected_total_bn"] and len(names) == ac["expected_forward_bn"]
    ckpt_stats = A.extract_bn_stats(net)
    eps_by_name = {n: m.eps for n, m in A.bn_modules(net).items()}
    input_size = resolve_eval_size(cfg["data"]["eval_size"])
    lg.log(f"eval_size={cfg['data']['eval_size']} -> input_size={input_size}; num_workers (thích nghi)={ac['num_workers']}; "
           f"batch={ac['batch_size']}; phương pháp={a.method} (+pooled1 cùng lượt)")

    ds = ACDCUnlabeled(paths["acdc_trainval_root"], ROOT / ac["list"], cfg["data"])
    assert ds.rgb_paths == read_list(ROOT / ac["list"]), "thứ tự khác listing"
    if a.check_determinism:
        ds.rgb_paths = ds.rgb_paths[: ac["determinism_check"]["n_images"]]
    else:
        assert len(ds) == ac["expected_n_images"], f"{len(ds)} ảnh != {ac['expected_n_images']}"
    lg.log(f"{len(ds)} ảnh từ {ac['list']}")

    guard = VramGuard.from_config(cfg["runtime"], log=lg.log) if dev == "cuda" else None
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    if a.check_determinism:
        runs = []
        for k in (1, 2):
            net_k = load_eval_model(ckpt, cfg["num_classes"], cfg["model"]["head_mid_chan"]).to(dev)
            lg.log(f"--- S3 lần {k} ---")
            _, mom, pooled = run_one(ac, cfg, ds, net_k, dev, guard, lg.log, input_size)
            runs.append((mom, pooled))
            del net_k
        tol = ac["determinism_check"]["rel_tol"]
        res = {}
        for i, nm in enumerate(("momentum", "pooled1")):
            eq = A.stats_equal(runs[0][i], runs[1][i])
            rel = A.max_abs_rel_diff(runs[0][i], runs[1][i])
            verdict = "ĐẠT (bằng từng bit)" if eq else ("ĐẠT theo dung sai" if rel <= tol else "CẦN HỎI")
            lg.log(f"S3 {nm}: bằng từng bit={eq}; max tương đối={rel:.3e} (dung sai {tol}) -> {verdict}")
            res[nm] = {"bitwise_equal": eq, "max_rel_diff": rel, "verdict": verdict}
        lg.save_metrics({"n_images": len(ds), "tolerance": tol, **res})
        return

    outs = {k: ROOT / ac[k]["out_dir"] / "bn_stats.pt" for k in ("momentum", "pooled1")}
    for f in outs.values():
        if f.exists():
            raise SystemExit(f"DỪNG: {f} đã tồn tại; từ chối ghi đè")
    t0 = time.perf_counter()
    passes, mom, pooled = run_one(ac, cfg, ds, net, dev, guard, lg.log, input_size)
    total = time.perf_counter() - t0
    mem = {}
    if dev == "cuda":
        mem = {"max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    result = {"method": a.method, "checkpoint_sha256": sha, "n_images": len(ds), "n_bn_total": total_bn,
              "passes": passes, "total_sec": total, "num_workers": ac["num_workers"], "batch_size": ac["batch_size"], **mem}
    for key, st in (("momentum", mom), ("pooled1", pooled)):
        unchanged = A.unchanged_modules(st, ckpt_stats)
        aux = [n for n in st if n not in names]
        aux_ok = all(n in unchanged for n in aux)
        lg.log(f"S1 {key}: BN khác checkpoint={total_bn - len(unchanged)}/{total_bn} (kỳ vọng {len(names)}); không đổi={len(unchanged)}: "
               f"{unchanged}; 8 BN aux giữ checkpoint={aux_ok}")
        meta = {"method": key, "checkpoint_sha256": sha, "list": ac["list"], "n_images": len(ds), "batch_size": ac["batch_size"],
                "n_passes": 1, "num_batches_tracked_convention": "số batch của lượt; aux giữ checkpoint"}
        sha_bn = A.save_bn_stats(st, outs[key], meta)
        lg.log(f"đã ghi {outs[key]} sha256={sha_bn}")
        result[key] = {"bn_stats_path": outs[key].relative_to(ROOT).as_posix(), "bn_stats_sha256": sha_bn,
                       "n_bn_updated": total_bn - len(unchanged), "unchanged_bn": unchanged, "aux_unchanged": aux_ok}
    s6 = A.compare_groups(pooled, mom, eps_by_name)
    lg.log("S6 (chỉ báo cáo, không ngưỡng): |var_pooled1 - var_momentum|/(var_pooled1+eps) và |mean_pooled1 - mean_momentum|/sqrt(var_pooled1+eps)")
    for g, v in s6.items():
        lg.log(f"S6 {g:<8} kênh={v['n_channels']:>5} var: trung vị={v['var_rel_median']:.3e} max={v['var_rel_max']:.3e}; "
               f"mean: trung vị={v['mean_rel_median']:.3e} max={v['mean_rel_max']:.3e}")
    result["S6"] = s6
    lg.log(f"thời gian tổng={total:.1f}s; {mem}")
    lg.save_metrics(result)


if __name__ == "__main__":
    main()
