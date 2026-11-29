"""Tiêu chí A (nạp checkpoint) và B (suy luận lành mạnh trên data_sample).

A1: aux_mode='train' + strict=True (khớp third_party_ref/evaluate.py:412-413).
A2: aux_mode='eval' + strict=False: missing phải rỗng, unexpected chỉ aux2/aux3/aux4/aux5_4.
B : 12 ảnh data_sample (train) qua predict_labels (eval, như evaluate.py:303-306); pixel accuracy
    (bỏ nhãn 255) CHỈ để kiểm lành mạnh, không dùng làm kết quả báo cáo.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

from _common import ROOT, load_config, setup_utf8, start_run, write_sample_list
from src.data.acdc_dataset import ACDCDataset
from src.engine.predict import predict_labels
from src.engine.seed import set_seed
from src.engine.sysinfo import env_lines
from src.models.build import build_model, load_eval_model, load_pretrained


def sample_images_or_stop(sample, list_path, lg, metrics):
    """Ghi danh sách ảnh của data_sample/ vào list_path và trả về danh sách đường dẫn tương đối.

    Không có ảnh nào (thiếu thư mục data_sample/ hoặc không có data_sample/rgb_anon/*.png): ghi thông báo tiếng Việt vào log
    và stderr, ghi metrics["B"] = {"error": ...} cùng kết quả A1/A2 đã có vào metrics.json, rồi thoát với mã 2
    (thay vì chia cho 0 ở bước tính pixel accuracy trung bình)."""
    rel = write_sample_list(sample, list_path)
    if not rel:
        msg = (f"DỪNG: không có ảnh nào trong {sample} (thiếu thư mục data_sample/ hoặc không có data_sample/rgb_anon/*.png). "
               "data_sample/ không đi kèm repo: tạo bằng `python -X utf8 scripts/pack_subsets.py --dataset acdc` rồi giải nén "
               "data_sample.zip vào đó (README mục 3). Kết quả A1 và A2 ở trên không phụ thuộc data_sample/ (đọc kết quả của chúng riêng).")
        lg.log(msg)
        metrics["B"] = {"error": msg}
        lg.save_metrics(metrics)
        print(msg, file=sys.stderr)
        raise SystemExit(2)
    return rel


def main():
    setup_utf8()
    cfg_path = ROOT / "configs" / "base.yaml"
    cfg = load_config(cfg_path)
    set_seed(cfg["seed"])
    lg, paths = start_run("check_checkpoint", cfg_path, cfg["seed"])
    for l in env_lines():
        lg.log(l)
    ckpt = ROOT / paths["pretrained_ckpt"]
    n = cfg["num_classes"]
    HM = cfg["model"]["head_mid_chan"]
    lg.log(f"model.head_mid_chan={HM} (thay model.head neu != 256)")
    metrics = {}

    # A1
    net = build_model(n, "train", HM)
    try:
        rep = load_pretrained(net, ckpt, strict=True)
        a1 = {"ok": True, "n_keys_checkpoint": rep["n_keys_checkpoint"]}
    except RuntimeError as e:
        a1 = {"ok": False, "error": str(e)}
    lg.log(f"A1 aux_mode=train strict=True: {a1}")
    # A2
    net2 = build_model(n, "eval", HM)
    rep = load_pretrained(net2, ckpt, strict=False)
    a2 = {"missing": rep["missing"], "unexpected_aux": rep["unexpected_aux"],
          "unexpected_non_aux": rep["unexpected_non_aux"],
          "ok": not rep["missing"] and not rep["unexpected_non_aux"]}
    lg.log(f"A2 aux_mode=eval strict=False: missing={len(rep['missing'])} "
           f"unexpected_aux={len(rep['unexpected_aux'])} unexpected_non_aux={len(rep['unexpected_non_aux'])} ok={a2['ok']}")
    lg.log("  unexpected_aux (toàn bộ): " + ", ".join(rep["unexpected_aux"]))
    if rep["unexpected_non_aux"]:
        lg.log("  CẦN HỎI - unexpected không phải aux: " + ", ".join(rep["unexpected_non_aux"]))
    metrics["A1"], metrics["A2"] = a1, a2

    # B
    net = load_eval_model(ckpt, n, HM)
    lg.log(f"mô hình eval: aux_mode={net.aux_mode} training={net.training}")
    sample = ROOT / paths["data_sample_dir"]
    with tempfile.TemporaryDirectory() as td:
        lst = Path(td) / "sample.txt"
        rel = sample_images_or_stop(sample, lst, lg, metrics)
        valid = set((ROOT / "splits" / "acdc_valid.txt").read_text(encoding="utf-8").split())
        in_valid = sum(r in valid for r in rel)
        lg.log(f"B: {len(rel)} ảnh data_sample; thuộc splits/acdc_valid.txt: {in_valid}; "
               f"thuộc acdc_train.txt: {len(rel) - in_valid}")
        ds = ACDCDataset(sample, lst, cfg["data"], "eval", seed=cfg["seed"], ignore_label=cfg["ignore_label"])
        accs = []
        for i in range(len(ds)):
            im, lb = ds[i]
            t0 = time.perf_counter()
            pred = predict_labels(net, im[None], lb.shape, cfg["data"])[0]
            dt = time.perf_counter() - t0
            keep = lb != cfg["ignore_label"]
            acc = float((pred[keep] == lb[keep]).float().mean())
            accs.append(acc)
            lg.log(f"  {Path(rel[i]).name}: out={tuple(pred.shape)} pixel_acc={acc:.4f} ({dt:.2f}s) "
                   f"{'valid' if rel[i] in valid else 'train'}")
        lg.log(f"B pixel_acc trung bình (CHỈ kiểm lành mạnh): {sum(accs)/len(accs):.4f}")
        metrics["B"] = {"n_images": len(rel), "n_in_valid": in_valid, "pixel_acc": accs,
                        "pixel_acc_mean": sum(accs) / len(accs), "note": "chỉ kiểm lành mạnh"}
    lg.save_metrics(metrics)
    print(json.dumps({"A1_ok": a1["ok"], "A2_ok": a2["ok"]}))


if __name__ == "__main__":
    main()
