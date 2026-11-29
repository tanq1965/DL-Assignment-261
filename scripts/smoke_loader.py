"""Smoke test data loader trên data_sample/ (CPU, không GPU, không checkpoint).

In theo mode eval và train: shape, dtype, min/max/mean/std ảnh sau chuẩn hoá, tập nhãn duy nhất,
tỉ lệ pixel 255, thời gian đọc mỗi ảnh; và xác nhận hai lần chạy cùng seed cho cùng kết quả.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.data.acdc_dataset import ACDCDataset, make_loader  # noqa: E402
from src.engine.config import load_config, load_paths  # noqa: E402
from src.engine.seed import set_seed  # noqa: E402


def sample_list(sample_dir, out):
    rel = sorted(p.relative_to(sample_dir).as_posix() for p in (sample_dir / "rgb_anon").rglob("*.png"))
    out.write_text("\n".join(rel) + "\n", encoding="utf-8", newline="\n")
    return len(rel)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    cfg = load_config(ROOT / "configs" / "base.yaml")
    data = cfg["data"]
    sample = ROOT / load_paths("local")["data_sample_dir"]
    set_seed(cfg["seed"])
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        lst = Path(td) / "sample.txt"
        n = sample_list(sample, lst)
        print(f"data_sample: {n} ảnh; seed={cfg['seed']} num_workers={data['num_workers']}")
        for mode in ("eval", "train"):
            ds = ACDCDataset(sample, lst, data, mode, seed=cfg["seed"], ignore_label=cfg["ignore_label"])
            print(f"\n== mode={mode}")
            print(f"{'ảnh':<46}{'img shape':<18}{'dtype':<15}{'min':>7}{'max':>7}{'mean':>8}{'std':>7}  {'lb shape':<14}{'255 (%)':>8}{'s/ảnh':>7}")
            labels_all = set()
            for i in range(len(ds)):
                t0 = time.perf_counter()
                im, lb = ds[i]
                dt = time.perf_counter() - t0
                u = set(torch.unique(lb).tolist())
                labels_all |= u
                name = Path(ds.rgb_paths[i]).name.replace("_rgb_anon.png", "")
                print(f"{name:<46}{str(tuple(im.shape)):<18}{str(im.dtype).replace('torch.', ''):<15}"
                      f"{im.min():7.2f}{im.max():7.2f}{im.mean():8.3f}{im.std():7.3f}  "
                      f"{str(tuple(lb.shape)):<14}{100*(lb == 255).float().mean():8.2f}{dt:7.2f}")
            print(f"tập nhãn duy nhất: {sorted(labels_all)}")
            ok = labels_all <= (set(range(cfg['num_classes'])) | {cfg["ignore_label"]})
            print(f"nhãn ⊂ {{0..18, 255}}: {ok}")

        # tái lập: hai lần chạy cùng seed
        ds = ACDCDataset(sample, lst, data, "train", seed=cfg["seed"])
        def run():
            dl = make_loader(ds, batch_size=2, shuffle=True, seed=cfg["seed"], num_workers=data["num_workers"])
            return [(x.clone(), y.clone()) for x, y in dl]
        a, b = run(), run()
        same = all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(a, b))
        print(f"\ntái lập (2 lần chạy cùng seed, train, shuffle): {'GIỐNG HỆT' if same else 'KHÁC'}")


if __name__ == "__main__":
    main()
