"""Đo bộ nhớ/thời gian (Bước 3b). Chỉ data_sample/ (train). Tham số trong configs/measure.yaml.

  --part eval   : suy luận batch 1, E1-E4, GPU (12 ảnh) rồi CPU (3 ảnh)
  --part train  : bước huấn luyện, crop 512x1024, full / head_aux_only, batch tăng dần (dừng khi OOM)
  --part data   : tốc độ DataLoader, CHỈ CPU
Phép đo, không phải kết quả huấn luyện/đánh giá. Không điền data.eval_size.
"""
import argparse
import tempfile
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F

from _common import ROOT, load_config, setup_utf8, start_run, write_sample_list
from src.data.acdc_dataset import ACDCDataset, make_loader
from src.engine import measure as M
from src.engine.predict import predict_labels
from src.engine.runtime import setup_runtime
from src.engine.seed import set_seed
from src.engine.sysinfo import env_lines
from src.models.build import build_model, load_eval_model, load_pretrained

RSS = lambda: psutil.Process().memory_info().rss / M.GIB  # noqa: E731


def setup_torch(mc, lg, use_cuda):
    """Gọi thiết lập chung (src/engine/runtime.py); measure.yaml phải khớp (TF32 tắt, benchmark tắt)."""
    assert not mc["cudnn_benchmark"] and not mc["allow_tf32"], "measure.yaml phải đặt cudnn_benchmark/allow_tf32 = false"
    setup_runtime(deterministic=False, log=lg.log)
    lg.log(f"dtype={mc['dtype']} (không autocast)")
    if use_cuda:
        assert torch.cuda.is_available(), "CUDA không có"


def log_env(lg):
    env = M.capture_env()
    txt = []
    for k, v in env.items():
        lg.log(f"--- {k} ---\n{v}")
        txt.append(f"--- {k} ---\n{v}\n")
    (lg.dir / "env_snapshot.txt").write_text("\n".join(txt), encoding="utf-8")


def warn_spread(lg, label, s, thr):
    if s["ratio_max_min"] > thr:
        lg.log(f"CẢNH BÁO lệch: {label}: lớn nhất/nhỏ nhất={s['ratio_max_min']:.2f} > {thr} (KHÔNG chạy lại)")


def sample_dataset(cfg, paths, mode, td, seed):
    sample = ROOT / paths["data_sample_dir"]
    lst = Path(td) / "sample.txt"
    rel = write_sample_list(sample, lst)
    return ACDCDataset(sample, lst, cfg["data"], mode, seed=seed, ignore_label=cfg["ignore_label"]), rel


def part_eval(cfg, paths, mc, lg):
    ec, seed = mc["eval"], cfg["seed"]
    dev = mc["device"]
    with tempfile.TemporaryDirectory() as td:
        ds, rel = sample_dataset(cfg, paths, "eval", td, seed)
        items = [ds[i] for i in range(min(len(ds), ec["n_images_gpu"]))]
    lg.log(f"{len(items)} ảnh data_sample (batch {ec['batch_size']})")
    net = load_eval_model(ROOT / paths["pretrained_ckpt"], cfg["num_classes"], cfg["model"]["head_mid_chan"])
    results = {"gpu": {}, "cpu": {}}

    def run_set(net, device, n_img, key):
        for name, opt in ec["options"].items():
            hw = list(items[0][1].shape)
            inp = M.net_input_size(opt["input_size"], hw, cfg["data"]["eval_round_divisor"])
            label = f"{name} danh nghĩa {opt['nominal'][0]}x{opt['nominal'][1]}, vào mạng {inp[0]}x{inp[1]}"

            def measure():
                if device == "cuda":
                    M.reset_peak(device)
                one = lambda im, lb: M.timed(lambda: predict_labels(  # noqa: E731
                    net, im[None].to(device), lb.shape, cfg["data"], opt["input_size"]), device)[1]
                for _ in range(ec["warmup"]):
                    one(*items[0])
                times = [one(*items[i]) for i in range(n_img)]
                r = {"label": label, "net_input": inp, "sec": M.summarize(times), "times": times, "rss_gib": RSS()}
                if device == "cuda":
                    r.update(M.mem_stats(device))
                return r

            r = M.guarded(measure, device)
            results[key][name] = r
            if r == "OOM":
                lg.log(f"[{key}] {label}: OOM")
                continue
            s = r["sec"]
            mem = f" allocated={r['max_allocated_gib']:.3f}GiB reserved={r['max_reserved_gib']:.3f}GiB" if device == "cuda" else ""
            lg.log(f"[{key}] {label}: n={s['n']} mean={s['mean']:.3f}s min={s['min']:.3f}s max={s['max']:.3f}s{mem} RSS={r['rss_gib']:.2f}GiB")
            warn_spread(lg, f"[{key}] {name}", s, ec["spread_warn_ratio"])

    net.to(dev)
    run_set(net, dev, len(items), "gpu")
    net.to("cpu")
    M.cleanup(dev)
    lg.log(f"CPU: torch.get_num_threads()={torch.get_num_threads()}")
    run_set(net, "cpu", ec["n_images_cpu"], "cpu")

    crit = ec["criterion"]
    e1 = results["gpu"].get("E1")
    if e1 and e1 != "OOM":
        ok, opt = M.criterion_check(e1["max_reserved_gib"], e1["sec"]["mean"], crit)
        lg.log(f"TIÊU CHÍ GHI TRƯỚC (E1 nếu reserved <= {crit['max_reserved_gib']} GiB và mean <= "
               f"{crit['max_mean_sec_per_image']} s): E1 reserved={e1['max_reserved_gib']:.3f} GiB, mean={e1['sec']['mean']:.3f} s "
               f"-> {'thoả' if ok else 'KHÔNG thoả'} -> phương án theo tiêu chí: {opt} (người dùng chốt, chưa điền eval_size)")
        results["criterion"] = {"e1_ok": ok, "option": opt}
    else:
        lg.log("TIÊU CHÍ GHI TRƯỚC: E1 OOM -> KHÔNG thoả -> phương án theo tiêu chí: " + crit["option_otherwise"])
        results["criterion"] = {"e1_ok": False, "option": crit["option_otherwise"]}
    lg.save_metrics(results)


def prepared_batch(cfg, paths, n, seed, td):
    ds, _ = sample_dataset(cfg, paths, "train", td, seed)
    items = [ds[i % len(ds)] for i in range(n)]
    return torch.stack([i[0] for i in items]), torch.stack([i[1] for i in items])


def train_steps(cfg, paths, tc, mode, bs, x, y, dev, lg):
    ign = cfg["ignore_label"]
    model = build_model(cfg["num_classes"], "train", cfg["model"]["head_mid_chan"])
    load_pretrained(model, ROOT / paths["pretrained_ckpt"], strict=True)
    n_train = M.set_trainable(model, mode)
    model.to(dev).train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tc["lr"], weight_decay=tc["weight_decay"])
    xb, yb = x[:bs].to(dev), y[:bs].to(dev)
    M.cleanup(dev)
    M.reset_peak(dev)

    def step():
        outs = model(xb)
        loss = F.cross_entropy(outs[0], yb, ignore_index=ign)
        for o in outs[1:]:
            loss = loss + tc["aux_weight"] * F.cross_entropy(o, yb, ignore_index=ign)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss

    for _ in range(tc["warmup_steps"]):
        step()
    times = [M.timed(step, dev)[1] for _ in range(tc["measure_steps"])]
    return {"n_trainable": n_train, "sec": M.summarize(times), "times": times, "rss_gib": RSS(), **M.mem_stats(dev)}


def part_train(cfg, paths, mc, lg):
    tc, dev, seed = mc["train"], mc["device"], cfg["seed"]
    assert list(tc["crop"]) == list(cfg["data"]["crop_size"]), "crop trong measure.yaml khác base.yaml"
    with tempfile.TemporaryDirectory() as td:
        x, y = prepared_batch(cfg, paths, tc["prepared_samples"], seed, td)
    lg.log(f"crop dựng sẵn trong RAM: x={tuple(x.shape)} y={tuple(y.shape)}")
    results = {}
    for mode in tc["configs"]:
        for bs in tc["batch_sizes"]:
            r = M.guarded(lambda: train_steps(cfg, paths, tc, mode, bs, x, y, dev, lg), dev)
            results[f"{mode}_b{bs}"] = r
            if r == "OOM":
                lg.log(f"[{mode}] batch {bs}: OOM (dừng cấu hình này)")
                break
            s = r["sec"]
            lg.log(f"[{mode}] batch {bs}: tham số train={r['n_trainable']} mean={s['mean']:.3f}s/bước min={s['min']:.3f} "
                   f"max={s['max']:.3f} allocated={r['max_allocated_gib']:.3f}GiB reserved={r['max_reserved_gib']:.3f}GiB RSS={r['rss_gib']:.2f}GiB")
            warn_spread(lg, f"[{mode}] batch {bs}", s, tc["spread_warn_ratio"])
    lg.save_metrics(results)


def part_data(cfg, paths, mc, lg):
    dc, seed = mc["data"], cfg["seed"]
    results = {}
    with tempfile.TemporaryDirectory() as td:
        ds, rel = sample_dataset(cfg, paths, "train", td, seed)
        total = dc["warmup_batches"] + dc["measure_batches"]
        for nw in dc["num_workers"]:
            for bs in dc["batch_sizes"]:
                idx = [i % len(ds) for i in range(total * bs)]  # lặp vòng data_sample
                dl = make_loader(ds, bs, False, seed, num_workers=nw, sampler=idx)
                it = iter(dl)
                times = []
                for b in range(total):
                    t0 = time.perf_counter()
                    next(it)
                    t = time.perf_counter() - t0
                    if b >= dc["warmup_batches"]:
                        times.append(t)
                del it, dl
                s = M.summarize(times)
                results[f"w{nw}_b{bs}"] = {"sec_per_batch": s, "times": times}
                lg.log(f"num_workers={nw} batch={bs}: mean={s['mean']:.3f}s/batch min={s['min']:.3f} max={s['max']:.3f} "
                       f"({s['mean']/bs:.3f}s/ảnh, n={s['n']} batch) RSS={RSS():.2f}GiB")
                # num_workers>0: worker chuẩn bị trước (prefetch) nên có batch chờ ~0 s; lệch lớn là bình thường
                warn_spread(lg, f"data num_workers={nw} batch={bs}" + (" (prefetch, lệch lớn là bình thường)" if nw > 0 else ""),
                            s, dc.get("spread_warn_ratio", 1.5))
    lg.log(f"CUDA đã khởi tạo trong phần data: {torch.cuda.is_initialized()} (kỳ vọng False)")
    results["cuda_initialized"] = torch.cuda.is_initialized()
    lg.save_metrics(results)


def main():
    setup_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "measure.yaml"))
    ap.add_argument("--part", required=True, choices=["eval", "train", "data"])
    a = ap.parse_args()
    mc = load_config(a.config)
    base_path = ROOT / "configs" / "base.yaml"
    cfg = load_config(base_path)
    set_seed(cfg["seed"])
    lg, paths = start_run(f"measure_{a.part}", a.config, cfg["seed"], extra_configs=[base_path])
    use_cuda = a.part != "data"
    for l in env_lines(gpu=use_cuda):  # phần data: không truy vấn GPU, để is_initialized() có nghĩa
        lg.log(l)
    lg.log(f"data.num_workers(base)={cfg['data']['num_workers']} data.eval_size={cfg['data']['eval_size']}")
    setup_torch(mc, lg, use_cuda)
    if use_cuda:
        log_env(lg)
    {"eval": part_eval, "train": part_train, "data": part_data}[a.part](cfg, paths, mc, lg)


if __name__ == "__main__":
    main()
