"""Tiêu chí D: kết quả eval không phụ thuộc cách gom batch (batch 2 ảnh một lần so với từng ảnh).

Mô hình dựng như repo gốc rồi aux_mode='eval' + model.eval() (third_party_ref/evaluate.py:303-306).
Đạt nếu tỉ lệ pixel có argmax giống nhau >= 99,99%.
"""
import random
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from _common import ROOT, load_config, setup_utf8, start_run, write_sample_list
from src.data.acdc_dataset import ACDCDataset
from src.data.transforms import resize_for_model, upsample_logits
from src.engine.predict import predict_labels
from src.engine.seed import set_seed
from src.engine.sysinfo import env_lines
from src.models.build import load_eval_model

THRESH = 0.9999


def logits_of(net, imgs, size, d):
    """Cùng đường đi với predict_labels (src/engine/predict.py), nhưng trả logits."""
    ac = bool(d["align_corners"])
    x = resize_for_model(imgs, None, d["eval_round_divisor"], ac)
    return upsample_logits(net(x)[0], size, ac)


@torch.no_grad()
def main():
    setup_utf8()
    cfg_path = ROOT / "configs" / "base.yaml"
    cfg = load_config(cfg_path)
    d = cfg["data"]
    seed = cfg["seed"]
    set_seed(seed)
    lg, paths = start_run("check_batch_invariance", cfg_path, seed)
    for l in env_lines():
        lg.log(l)
    net = load_eval_model(ROOT / paths["pretrained_ckpt"], cfg["num_classes"], cfg["model"]["head_mid_chan"])  # evaluate.py:303-306
    lg.log(f"model.eval() đã gọi trong load_eval_model (src/models/build.py); net.training={net.training}, "
           f"aux_mode={net.aux_mode}")
    n_train_mode = [n for n, m in net.named_modules() if m.training]
    bn_no_running = [n for n, m in net.named_modules()
                     if isinstance(m, nn.modules.batchnorm._BatchNorm) and not m.track_running_stats]
    lg.log(f"module còn ở training mode: {len(n_train_mode)}; BatchNorm không track_running_stats "
           f"(sẽ dùng thống kê batch ở eval): {len(bn_no_running)}")
    sample = ROOT / paths["data_sample_dir"]
    with tempfile.TemporaryDirectory() as td:
        lst = Path(td) / "sample.txt"
        rel = write_sample_list(sample, lst)
        ds = ACDCDataset(sample, lst, d, "eval", seed=seed, ignore_label=cfg["ignore_label"])
        idx = sorted(random.Random(seed).sample(range(len(ds)), 2))
        lg.log("2 ảnh: " + ", ".join(Path(rel[i]).name for i in idx))
        items = [ds[i] for i in idx]
    imgs = torch.stack([it[0] for it in items])
    size = items[0][1].shape
    lg_b = logits_of(net, imgs, size, d)
    lg_s = torch.cat([logits_of(net, imgs[i:i + 1], size, d) for i in range(2)])
    pred_b = predict_labels(net, imgs, size, d)
    pred_s = torch.cat([predict_labels(net, imgs[i:i + 1], size, d) for i in range(2)])
    assert torch.equal(pred_b, lg_b.argmax(1)) and torch.equal(pred_s, lg_s.argmax(1)), "logits_of lệch predict_labels"
    maxdiff = float((lg_b - lg_s).abs().max())
    agree = float((pred_b == pred_s).float().mean())
    lg.log(f"max |logits batch2 - logits batch1| = {maxdiff:.3e}; tỉ lệ argmax giống nhau = {agree:.6f} "
           f"(ngưỡng {THRESH}) -> {'ĐẠT' if agree >= THRESH else 'KHÔNG ĐẠT'}")
    lg.save_metrics({"max_abs_logit_diff": maxdiff, "argmax_agreement": agree, "threshold": THRESH,
                     "passed": agree >= THRESH, "modules_in_training_mode": n_train_mode,
                     "bn_without_running_stats": bn_no_running})


if __name__ == "__main__":
    main()
