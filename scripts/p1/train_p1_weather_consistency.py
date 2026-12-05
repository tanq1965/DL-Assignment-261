"""Train method P (Person B): weather-aug (fog/night, src/data/p1/weather_aug.py) + consistency loss
(src/engine/p1/losses.py) trên BiSeNetV2, ACDC train CÓ nhãn (splits/acdc_train.txt).

Mã của B (Person B) nằm trong các thư mục con `p1/` song song với mã của A (dễ rà soát/diff theo người):
src/data/p1/, src/engine/p1/, scripts/p1/, configs/p1/, tests/p1/.

  python -X utf8 scripts/p1/train_p1_weather_consistency.py --config configs/p1/train_p1_weather_consistency.yaml
  python -X utf8 scripts/p1/train_p1_weather_consistency.py --config configs/p1/train_p1_weather_consistency.yaml --overfit-check

--overfit-check: sanity trên MỘT batch cố định của data_sample/ (giống scripts/overfit_one_batch.py),
chạy TRƯỚC khi train dài trên dữ liệu thật/GPU chia sẻ.

Đóng băng model.detail + model.segment (hai nhánh backbone đã pretrain trên Cityscapes, bisenetv2.py:318-320);
chỉ train model.bga + model.head + 4 đầu phụ (aux2/aux3/aux4/aux5_4). BatchNorm của hai nhánh đóng băng được
đặt .eval() một lần sau khi gọi model.train() (không gọi model.train() lại sau đó), để thống kê BN của
backbone không bị cập nhật trong lúc train (cùng lưu ý A ghi ở docs/HANDOFF.md §2).

Hai view (clean, weather) chia sẻ cùng crop/flip (src/data/p1/weather_consistency_dataset.py).
loss = CE(main+aux, view clean) + CE(main+aux, view weather) + consistency.weight * consistency_loss.

KHÔNG sửa file chung (src/data/acdc_dataset.py, src/data/transforms.py, scripts/eval_model.py, splits/).
"""
import argparse
import random
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/ (chứa _common.py)

from _common import ROOT, load_config, setup_utf8, start_run, write_sample_list  # noqa: E402
from src.data.acdc_dataset import make_loader  # noqa: E402
from src.data.p1.weather_consistency_dataset import ACDCWeatherConsistencyDataset  # noqa: E402
from src.engine.p1.losses import ce_main_plus_aux, consistency_loss  # noqa: E402
from src.engine.runtime import VramGuard, require_device, setup_runtime, sha256_file  # noqa: E402
from src.engine.seed import set_seed  # noqa: E402
from src.engine.sysinfo import env_lines  # noqa: E402
from src.models.build import build_model, load_pretrained  # noqa: E402

FROZEN_BRANCHES = ("detail", "segment")


def freeze_backbone(model):
    """Đóng băng tham số + đông cứng BN của detail/segment. Gọi MỘT LẦN; không gọi model.train() sau đó
    (sẽ đặt lại các nhánh này về train mode, mất tác dụng đông cứng BN)."""
    for name in FROZEN_BRANCHES:
        for p in getattr(model, name).parameters():
            p.requires_grad_(False)
    model.train()
    for name in FROZEN_BRANCHES:
        getattr(model, name).eval()


def n_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def step_loss(model, x_clean, x_weather, y, ign, aux_weight, kind, weight):
    outs_clean = model(x_clean)
    outs_weather = model(x_weather)
    loss_clean = ce_main_plus_aux(outs_clean, y, ign, aux_weight)
    loss_weather = ce_main_plus_aux(outs_weather, y, ign, aux_weight)
    loss_cons = consistency_loss(outs_clean[0], outs_weather[0], kind)
    loss = loss_clean + loss_weather + weight * loss_cons
    return loss, loss_clean, loss_weather, loss_cons


def run_overfit_check(model, opt, cfg, ec, lg, paths, guard, dev):
    sample = ROOT / paths["data_sample_dir"]
    if not sample.exists():
        raise SystemExit(f"DỪNG: thiếu {sample} (cần cho --overfit-check)")
    oc = ec["overfit_check"]
    with tempfile.TemporaryDirectory() as td:
        lst = Path(td) / "sample.txt"
        rel = write_sample_list(sample, lst)
        ds = ACDCWeatherConsistencyDataset(sample, lst, cfg["data"], ec["weather"], seed=cfg["seed"],
                                            ignore_label=cfg["ignore_label"])
        idx = sorted(random.Random(cfg["seed"]).sample(range(len(ds)), oc["batch_size"]))
        lg.log("ảnh trong batch: " + ", ".join(Path(rel[i]).name for i in idx))
        items = [ds[i] for i in idx]  # lấy MỘT lần rồi giữ nguyên (như overfit_one_batch.py)
    xc = torch.stack([it[0] for it in items]).to(dev)
    xw = torch.stack([it[1] for it in items]).to(dev)
    y = torch.stack([it[2] for it in items]).to(dev)
    lg.log(f"batch: x_clean={tuple(xc.shape)}, x_weather={tuple(xw.shape)}, y={tuple(y.shape)}")

    ign, aux_w = cfg["ignore_label"], ec["aux_weight"]
    kind, weight = ec["consistency"]["kind"], ec["consistency"]["weight"]
    steps = oc["steps"]
    losses = []
    for step in range(steps):
        loss, loss_clean, loss_weather, loss_cons = step_loss(model, xc, xw, y, ign, aux_w, kind, weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss))
        if guard is not None:
            guard.check(step + 1)
        if (step + 1) % oc["log_every"] == 0 or step + 1 == steps:
            lg.log(f"bước {step+1}/{steps} loss={losses[-1]:.4f} (ce_clean={float(loss_clean):.4f} "
                   f"ce_weather={float(loss_weather):.4f} cons={float(loss_cons):.4f})")
    first, last = losses[0], losses[-1]
    ratio = last / first
    passed = last <= oc["loss_ratio_threshold"] * first
    lg.log(f"overfit-check: loss đầu={first:.4f} loss cuối={last:.4f} tỉ lệ={ratio:.4f} "
           f"(ngưỡng {oc['loss_ratio_threshold']}) -> {'ĐẠT' if passed else 'KHÔNG ĐẠT'}")
    lg.save_metrics({"overfit_check": True, "loss_first": first, "loss_last": last, "ratio": ratio,
                     "passed": passed, "losses": losses, "batch_images": [Path(rel[i]).name for i in idx]})


def run_training(model, opt, cfg, ec, lg, paths, guard, dev, max_steps=None):
    """max_steps: khác None -> dừng SỚM sau đúng ngần ấy bước (có thể giữa epoch), dùng để đo thời
    gian/VRAM thật trên dữ liệu thật trước khi chốt ec['epochs'] cho lần train đầy đủ (KHÔNG phải một
    lần train thật — xem docstring --max-steps ở main()). Không đổi RandomWeather/consistency/freeze —
    chỉ thêm khả năng dừng sớm, method giữ nguyên làm đối chứng."""
    root = paths["acdc_trainval_root"]
    ds = ACDCWeatherConsistencyDataset(root, ROOT / ec["list"], cfg["data"], ec["weather"], seed=cfg["seed"],
                                        ignore_label=cfg["ignore_label"])
    assert len(ds) == ec["expected_n_images"], f"{len(ds)} ảnh != {ec['expected_n_images']}"
    lg.log(f"{len(ds)} ảnh từ {ec['list']}; weather={ds.weather.kinds}")
    loader = make_loader(ds, ec["batch_size"], True, cfg["seed"], num_workers=cfg["data"]["num_workers"])
    steps_per_epoch = len(loader)
    lg.log(f"steps_per_epoch={steps_per_epoch} (batch_size={ec['batch_size']})")

    ign, aux_w = cfg["ignore_label"], ec["aux_weight"]
    kind, weight = ec["consistency"]["kind"], ec["consistency"]["weight"]
    save_every = ec.get("save_every_epochs", 0)
    losses, step = [], 0
    t0 = time.perf_counter()
    stopped_early = False
    for epoch in range(1, ec["epochs"] + 1):
        epoch_losses = []
        for x_clean, x_weather, y in loader:
            step += 1
            x_clean, x_weather, y = x_clean.to(dev), x_weather.to(dev), y.to(dev)
            loss, loss_clean, loss_weather, loss_cons = step_loss(model, x_clean, x_weather, y, ign, aux_w,
                                                                   kind, weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss))
            epoch_losses.append(float(loss))
            if guard is not None:
                guard.check(step)
            if step % ec["log_every"] == 0:
                lg.log(f"epoch {epoch}/{ec['epochs']} bước {step} loss={losses[-1]:.4f} "
                       f"(ce_clean={float(loss_clean):.4f} ce_weather={float(loss_weather):.4f} "
                       f"cons={float(loss_cons):.4f}) {time.perf_counter()-t0:.1f}s")
            if max_steps is not None and step >= max_steps:
                stopped_early = True
                break
        if stopped_early:
            elapsed = time.perf_counter() - t0
            lg.log(f"DỪNG SỚM (--max-steps={max_steps}) ở bước {step} giữa epoch {epoch}: "
                   f"{elapsed:.1f}s cho {step} bước -> ước lượng {elapsed/step*steps_per_epoch:.1f}s/epoch "
                   f"({steps_per_epoch} bước/epoch). ĐÂY LÀ ĐO THỜI GIAN, KHÔNG PHẢI CHECKPOINT DÙNG ĐỂ EVAL.")
            break
        lg.log(f"hết epoch {epoch}/{ec['epochs']}: loss trung bình epoch="
               f"{sum(epoch_losses)/len(epoch_losses):.4f} ({time.perf_counter()-t0:.1f}s)")
        if save_every and epoch % save_every == 0 and epoch != ec["epochs"]:
            p = lg.dir / f"model_epoch{epoch}.pt"
            torch.save(model.state_dict(), p)
            lg.log(f"đã ghi checkpoint tạm {p} sha256={sha256_file(p)}")
    return losses, step, steps_per_epoch


def main():
    setup_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "p1" / "train_p1_weather_consistency.yaml"))
    ap.add_argument("--overfit-check", action="store_true",
                    help="chạy sanity trên MỘT batch cố định của data_sample/ trước khi train dài")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="'train ngắn': dừng sớm sau N bước trên DỮ LIỆU THẬT (acdc_train, không phải "
                         "batch cố định của --overfit-check), để đo thời gian/epoch + VRAM thật trước khi "
                         "chốt epochs cho train dài. Checkpoint sinh ra (model_partial.pt) KHÔNG dùng để eval.")
    a = ap.parse_args()
    ec = load_config(a.config)
    base_path = ROOT / "configs" / "base.yaml"
    cfg = load_config(base_path)
    assert ec["optimizer"] == "AdamW", "chỉ hỗ trợ AdamW"
    set_seed(cfg["seed"])
    suffix = "_overfit_check" if a.overfit_check else (f"_timing_{a.max_steps}steps" if a.max_steps else "")
    name = ec["name"] + suffix
    lg, paths = start_run(name, a.config, cfg["seed"], extra_configs=[base_path])
    for l in env_lines():
        lg.log(l)
    setup_runtime(cfg["runtime"]["deterministic"], log=lg.log)
    dev = require_device(ec["device"])

    ckpt = ROOT / paths["pretrained_ckpt"]
    sha = sha256_file(ckpt)
    lg.log(f"checkpoint gốc={paths['pretrained_ckpt']} sha256={sha}")
    hm = cfg["model"]["head_mid_chan"]
    model = build_model(cfg["num_classes"], "train", hm)
    load_pretrained(model, ckpt, strict=True)
    model.to(dev)
    freeze_backbone(model)
    lg.log(f"đóng băng {FROZEN_BRANCHES}; tham số train={n_trainable(model)}; model.training={model.training} "
           f"detail.training={model.detail.training} segment.training={model.segment.training}")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=ec["lr"], weight_decay=ec["weight_decay"])
    guard = VramGuard.from_config(cfg["runtime"], log=lg.log) if dev == "cuda" else None
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    if a.overfit_check:
        return run_overfit_check(model, opt, cfg, ec, lg, paths, guard, dev)

    losses, n_steps, steps_per_epoch = run_training(model, opt, cfg, ec, lg, paths, guard, dev,
                                                     max_steps=a.max_steps)
    mem = {}
    if dev == "cuda":
        mem = {"max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    out = lg.dir / ("model_partial.pt" if a.max_steps else "model_final.pt")
    torch.save(model.state_dict(), out)
    out_sha = sha256_file(out)
    lg.log(f"đã ghi {out} sha256={out_sha}; {mem}")
    lg.save_metrics({
        "checkpoint": paths["pretrained_ckpt"], "checkpoint_sha256": sha, "head_mid_chan": hm,
        "frozen_branches": list(FROZEN_BRANCHES), "n_trainable": n_trainable(model),
        "epochs": ec["epochs"], "n_steps": n_steps, "steps_per_epoch": steps_per_epoch,
        "batch_size": ec["batch_size"], "partial_run": bool(a.max_steps), "max_steps": a.max_steps,
        "list": ec["list"], "weather": ec["weather"], "consistency": ec["consistency"],
        "aux_weight": ec["aux_weight"], "loss_last": losses[-1],
        "model_path": out.relative_to(ROOT).as_posix(), "model_sha256": out_sha, **mem,
    })


if __name__ == "__main__":
    main()
