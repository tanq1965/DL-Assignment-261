"""Xuất state_dict ĐẦY ĐỦ (đủ 5 đầu ra, gồm 4 đầu phụ) từ B2/B3 (best_params.pt) hoặc B1 (bn_stats.pt) để
scripts/p1/eval_p1_weather_consistency.py của nhánh final nạp được bằng --model-ckpt (strict).

  python -X utf8 scripts/export_full_state.py --run-dir <train_out>/e20/<run_id>        # B2/B3
  python -X utf8 scripts/export_full_state.py --bn-stats runs/bn_stats/b1_adabn_exact/bn_stats.pt   # B1

Cách dựng giống eval_model.py: load_eval_model (checkpoint gốc, strict) rồi FT.load_finetuned (B2/B3) hoặc
load_bn_stats (B1), sau đó state_dict() (khoá giống build_model(19, "train", 256)). KHÔNG ghi vào train_out hay
runs/bn_stats; mặc định ghi vào runs/exports/ (xem default_out). Không ghi đè file có sẵn. File chỉ chứa tensor CPU
(nạp được bằng torch.load(weights_only=True)). Không cần GPU, không đọc dữ liệu ảnh.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine import finetune as FT  # noqa: E402
from src.engine.adabn import load_bn_stats  # noqa: E402
from src.engine.config import load_config, load_paths  # noqa: E402
from src.models.build import load_eval_model  # noqa: E402

OUT_NAME = "full_state_dict.pt"


def export_full_state(pretrained, *, best_params=None, bn_stats=None, n_classes=19, head_mid_chan=256):
    """Trả state_dict đầy đủ (tensor CPU, thứ tự khoá của build_model). Đúng MỘT trong best_params / bn_stats.
    best_params: đường dẫn best_params.pt ({"method","state","meta"}); nạp strict theo method. bn_stats: đường dẫn
    bn_stats.pt; nạp strict (tập BN trùng khít), chỉ đổi running_mean/running_var/num_batches_tracked."""
    if (best_params is None) == (bn_stats is None):
        raise ValueError("cần đúng một trong best_params / bn_stats")
    net = load_eval_model(pretrained, n_classes, head_mid_chan)
    if best_params is not None:
        obj = torch.load(best_params, map_location="cpu", weights_only=True)
        FT.load_finetuned(net, obj["state"], obj["method"])
    else:
        load_bn_stats(net, bn_stats)
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def save_state(sd, out):
    """Ghi file tạm rồi đổi tên; TỪ CHỐI ghi đè. Trả sha256."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"từ chối ghi đè {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(sd, tmp)
    os.replace(tmp, out)
    return sha256_file(out)


def default_out(root, run_dir=None, bn_stats=None):
    """B2/B3: <root>/runs/exports/<thư mục cha của run>/<run_id>/full_state_dict.pt (vd runs/exports/e20/b2_lr1e-3_s0).
    B1: <root>/runs/exports/<thư mục cha của bn_stats.pt>/full_state_dict.pt (vd runs/exports/b1_adabn_exact)."""
    root = Path(root)
    if run_dir is not None:
        run_dir = Path(run_dir)
        return root / "runs" / "exports" / run_dir.parent.name / run_dir.name / OUT_NAME
    return root / "runs" / "exports" / Path(bn_stats).parent.name / OUT_NAME


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-dir", help="thư mục một lần chạy B2/B3 (chứa best_params.pt)")
    g.add_argument("--bn-stats", help="file bn_stats.pt của B1")
    ap.add_argument("--out", default=None, help="đường dẫn file ra (mặc định: runs/exports/..., xem default_out)")
    return ap.parse_args(argv)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    a = parse_args(argv)
    cfg = load_config(ROOT / "configs" / "base.yaml")
    paths = load_paths("local")
    pretrained = ROOT / paths["pretrained_ckpt"]
    run_dir = Path(a.run_dir) if a.run_dir else None
    bn = Path(a.bn_stats) if a.bn_stats else None
    out = Path(a.out) if a.out else default_out(ROOT, run_dir, bn)
    if out.exists():                                   # báo sớm, trước khi dựng mô hình
        raise SystemExit(f"DỪNG: {out} đã có, từ chối ghi đè")
    src = run_dir / "best_params.pt" if run_dir else bn
    if not src.is_file():
        raise SystemExit(f"DỪNG: thiếu {src}")
    print(f"checkpoint gốc={pretrained} sha256={sha256_file(pretrained)}")
    print(f"nguồn={src} sha256={sha256_file(src)}")
    if run_dir:
        meta = torch.load(src, map_location="cpu", weights_only=True).get("meta") or {}
        print(f"meta best_params: {meta}")
    sd = export_full_state(pretrained, best_params=src if run_dir else None, bn_stats=bn,
                           n_classes=cfg["num_classes"], head_mid_chan=cfg["model"]["head_mid_chan"])
    sha = save_state(sd, out)
    print(f"đã ghi {out} ({len(sd)} khoá) sha256={sha}")


if __name__ == "__main__":
    main()
