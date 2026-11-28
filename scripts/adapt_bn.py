"""Thích nghi BN (AdaBN) trên acdc_train.txt, không nhãn, MỘT lượt. Xem src/engine/adabn.py và configs/adapt_bn.yaml.

  python -X utf8 scripts/adapt_bn.py --method momentum                      # sinh hai độ nhạy: momentum VÀ pooled1 (B1 chính là --method exact)
  python -X utf8 scripts/adapt_bn.py --method momentum --check-determinism  # S3, không ghi bn_stats
  python -X utf8 scripts/adapt_bn.py --config configs/adapt_bn_exact.yaml --method exact   # B1-exact (gộp chính xác từng tầng)
  python -X utf8 scripts/adapt_bn.py --config configs/adapt_bn_exact.yaml --method exact --check-determinism
Lưu runs/bn_stats/b1_adabn_momentum/bn_stats.pt và runs/bn_stats/b1_adabn_pooled1/bn_stats.pt (62 BN; 8 BN aux =
checkpoint). Từ chối ghi đè. Phương pháp lặp điểm bất động KHÔNG có ở đây (không hội tụ trong thử nghiệm sơ bộ).
--method exact: tập con mỗi `subset_stride` ảnh của listing, thích nghi theo từng tầng (adabn.adapt_exact), lưu
runs/bn_stats/b1_adabn_exact/bn_stats.pt; kiểm S1, S3, S4, S7, S8. Thống kê được ghi trước ra bn_stats.unverified.pt và
chỉ đổi tên thành bn_stats.pt khi S7 đạt; S7 vượt dung sai thì giữ file unverified, thoát mã 4. Từ chối bắt đầu nếu
một trong hai file đã có.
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


def make_batches_factory(ds, ac, cfg):
    """Hàm trả iterable batch mỗi lượt. persistent_workers=true: MỘT DataLoader duyệt lại mỗi lượt (không shuffle)."""
    nw = ac["num_workers"]
    if ac.get("persistent_workers", False):
        loader = make_loader(ds, ac["batch_size"], False, cfg["seed"], num_workers=nw, persistent_workers=True)
        return lambda: loader
    return lambda: make_loader(ds, ac["batch_size"], False, cfg["seed"], num_workers=nw)


def main_exact(a):
    ac = load_config(a.config)
    assert ac["method"] == "exact", f"config {a.config} không phải phương pháp exact"
    base_path = ROOT / "configs" / "base.yaml"
    cfg = load_config(base_path)
    set_seed(cfg["seed"])
    name = f"{ac['name']}_exact" + ("_determinism" if a.check_determinism else "")
    lg, paths = start_run(name, a.config, cfg["seed"], extra_configs=[base_path])
    for l in env_lines():
        lg.log(l)
    setup_runtime(cfg["runtime"]["deterministic"], log=lg.log)
    dev = ac["device"]
    assert dev != "cuda" or torch.cuda.is_available()

    if not a.check_determinism:  # S3 không ghi gì vào thư mục đích
        A.check_exact_target_free(ROOT / ac["exact"]["out_dir"])
    full = read_list(ROOT / ac["list"])
    stride = ac["subset_stride"]
    subset = full[::stride]
    tr, va = set(full), set(read_list(ROOT / "splits" / "acdc_valid.txt"))
    assert not tr & va, "acdc_train giao acdc_valid"
    assert not any({"val", "test"} & set(p.split("/")) for p in tr), "list có phần tử val/test"
    lg.log(f"S4: {len(tr)} ảnh train, {len(va)} ảnh valid, giao = 0")
    lg.log(f"tập con: dòng chỉ số 0, {stride}, {2 * stride}, ... của {ac['list']}: {len(subset)} ảnh")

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
    lg.log(f"eval_size={cfg['data']['eval_size']} -> input_size={input_size}; num_workers={ac['num_workers']}; "
           f"persistent_workers={ac.get('persistent_workers', False)}; batch={ac['batch_size']}; phương pháp=exact")

    ds = ACDCUnlabeled(paths["acdc_trainval_root"], ROOT / ac["list"], cfg["data"])
    assert ds.rgb_paths == full, "thứ tự khác listing"
    if a.check_determinism:
        ds.rgb_paths = subset[: ac["determinism_check"]["n_images"]]
    else:
        ds.rgb_paths = subset
        assert len(ds) == ac["expected_n_images"], f"{len(ds)} ảnh != {ac['expected_n_images']}"
    lg.log(f"{len(ds)} ảnh dùng để thích nghi")

    prepare = A.make_prepare(dev, input_size, cfg["data"]["eval_round_divisor"], cfg["data"]["align_corners"])
    guard = VramGuard.from_config(cfg["runtime"], log=lg.log) if dev == "cuda" else None
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    make_batches = make_batches_factory(ds, ac, cfg)
    example = [torch.zeros(1, 3, 64, 64, device=dev), torch.zeros(1, 3, 96, 128, device=dev)]

    if a.check_determinism:
        runs = []
        for k in (1, 2):
            net_k = load_eval_model(ckpt, cfg["num_classes"], cfg["model"]["head_mid_chan"]).to(dev)
            lg.log(f"--- S3 lần {k} ---")
            info, st, _, _ = A.adapt_exact(net_k, make_batches, prepare, example_inputs=example, guard=guard)
            lg.log(f"exact: {info['n_batches']} batch x {info['n_bn_updated']} lượt, {info['sec']:.1f}s")
            runs.append(st)
            del net_k
        tol = ac["determinism_check"]["rel_tol"]
        eq = A.stats_equal(runs[0], runs[1])
        rel = A.max_abs_rel_diff(runs[0], runs[1])
        verdict = "ĐẠT (bằng từng bit)" if eq else ("ĐẠT theo dung sai" if rel <= tol else "CẦN HỎI")
        lg.log(f"S3 exact: bằng từng bit={eq}; max tương đối={rel:.3e} (dung sai {tol}) -> {verdict}")
        lg.save_metrics({"n_images": len(ds), "tolerance": tol, "exact": {"bitwise_equal": eq, "max_rel_diff": rel, "verdict": verdict}})
        return

    out_dir = ROOT / ac["exact"]["out_dir"]
    t0 = time.perf_counter()
    info, st, n_samples, order = A.adapt_exact(net, make_batches, prepare, example_inputs=example, guard=guard, log=lg.log)
    total = time.perf_counter() - t0
    mem = {}
    if dev == "cuda":
        mem = {"max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    lg.log("thứ tự thực thi BN: " + ", ".join(order))
    lg.log("số mẫu mỗi kênh của từng BN (số ảnh x số điểm ảnh; BN ở CEBlock mỗi ảnh một mẫu):")
    for n in order:
        lg.log(f"  n_samples {n} = {n_samples[n]}")
    unchanged = A.unchanged_modules(st, ckpt_stats)
    aux_ok = all(n in unchanged for n in st if n not in names)
    lg.log(f"S1 exact: BN khác checkpoint={total_bn - len(unchanged)}/{total_bn} (kỳ vọng {len(names)}); không đổi={len(unchanged)}: "
           f"{unchanged}; 8 BN aux giữ checkpoint={aux_ok}")
    meta = {"method": "exact", "checkpoint_sha256": sha, "list": ac["list"], "subset_stride": stride, "n_images": len(ds),
            "batch_size": ac["batch_size"], "n_passes": len(order),
            "num_batches_tracked_convention": "số batch của lượt; aux giữ checkpoint"}
    out = out_dir / A.EXACT_FINAL
    result = {"method": "exact", "checkpoint_sha256": sha, "n_images": len(ds), "subset_stride": stride, "n_bn_total": total_bn,
              "n_passes": len(order), "total_sec": total, "sec_per_pass": info["sec_per_pass"], "order": order,
              "n_samples": n_samples, "num_workers": ac["num_workers"], "persistent_workers": ac.get("persistent_workers", False),
              "batch_size": ac["batch_size"], "bn_stats_path": out.relative_to(ROOT).as_posix(),
              "n_bn_updated": total_bn - len(unchanged), "unchanged_bn": unchanged, "aux_unchanged": aux_ok, **mem}
    tol7 = ac["s7"]["rel_tol"]

    def verify(path):
        """S7: nạp lại chính file vừa ghi vào mô hình mới, một lượt forward đủ trên cùng dữ liệu."""
        net7 = load_eval_model(ckpt, cfg["num_classes"], cfg["model"]["head_mid_chan"]).to(dev)
        A.load_bn_stats(net7, path)
        t7 = time.perf_counter()
        r = A.verify_exact(net7, make_batches, prepare, guard=guard)
        lg.log(f"S7: max tương đối theo 54 BN={r['max_rel']:.3e} (BN {r['worst_bn']}); dung sai {tol7}; {time.perf_counter() - t7:.1f}s")
        return r

    def on_fail(s7, sha_bn):
        result.update({"bn_stats_unverified": (out_dir / A.EXACT_UNVERIFIED).relative_to(ROOT).as_posix(),
                       "bn_stats_sha256": sha_bn, "bn_stats_path": None,
                       "S7": {"max_rel": s7["max_rel"], "worst_bn": s7["worst_bn"], "tolerance": tol7,
                              "verdict": "CẦN HỎI", "per_bn": s7["per_bn"]}})
        lg.save_metrics(result)

    out, sha_bn, s7 = A.publish_verified(st, out_dir, meta, verify, tol7, log=lg.log, on_fail=on_fail)
    result["bn_stats_sha256"] = sha_bn
    result["S7"] = {"max_rel": s7["max_rel"], "worst_bn": s7["worst_bn"], "tolerance": tol7, "verdict": "ĐẠT", "per_bn": s7["per_bn"]}

    # S8 (chỉ báo cáo): khác biệt theo nhóm giữa exact và momentum / pooled1 (exact ở vai trò mẫu số, như S6)
    for key in ("momentum", "pooled1"):
        p = ROOT / ac["s8"][key]
        if not p.is_file():
            lg.log(f"S8: không có {p}, bỏ qua {key}")
            continue
        other = torch.load(p, map_location="cpu", weights_only=True)["bn_stats"]
        s8 = A.compare_groups(st, other, eps_by_name)
        lg.log(f"S8 (chỉ báo cáo, không ngưỡng) exact so với {key}: |var_exact - var_{key}|/(var_exact+eps) và |mean_exact - mean_{key}|/sqrt(var_exact+eps)")
        for g, v in s8.items():
            lg.log(f"S8 {key:<8} {g:<8} kênh={v['n_channels']:>5} var: trung vị={v['var_rel_median']:.3e} max={v['var_rel_max']:.3e}; "
                   f"mean: trung vị={v['mean_rel_median']:.3e} max={v['mean_rel_max']:.3e}")
        result[f"S8_{key}"] = s8
    lg.log(f"thời gian thích nghi={total:.1f}s; {mem}")
    lg.save_metrics(result)


def main():
    setup_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "adapt_bn.yaml"))
    ap.add_argument("--method", required=True, choices=["momentum", "exact"])
    ap.add_argument("--check-determinism", action="store_true")
    a = ap.parse_args()
    if a.method == "exact":
        return main_exact(a)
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
