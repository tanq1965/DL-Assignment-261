"""Tiện ích đo bộ nhớ/thời gian (Bước 3b). Không phụ thuộc checkpoint."""
import gc
import math
import subprocess
import time

import torch

from src.data.transforms import round_up_size
from src.models.build import AUX_RE

GIB = 2 ** 30


def cleanup(device="cpu"):
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def sync(device="cpu"):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn, device="cpu"):
    """Chạy fn(), đồng bộ CUDA trước và sau; trả (kết quả, giây)."""
    sync(device)
    t0 = time.perf_counter()
    out = fn()
    sync(device)
    return out, time.perf_counter() - t0


def guarded(fn, device="cpu"):
    """Chạy fn(); nếu hết bộ nhớ GPU trả 'OOM' thay vì crash; luôn dọn bộ nhớ sau đó."""
    try:
        res = fn()
    except torch.cuda.OutOfMemoryError:
        res = "OOM"
    cleanup(device)
    return res


def summarize(times):
    mean = sum(times) / len(times)
    mn, mx = min(times), max(times)
    return {"mean": mean, "min": mn, "max": mx, "ratio_max_min": mx / mn if mn > 0 else math.inf, "n": len(times)}


def net_input_size(input_size, image_hw, divisor=32):
    """Kích thước thực tế vào mạng ([H,W]) theo resize_for_model."""
    return round_up_size(list(input_size) if input_size is not None else list(image_hw), divisor)


def mem_stats(device="cuda"):
    return {"max_allocated_gib": torch.cuda.max_memory_allocated(device) / GIB,
            "max_reserved_gib": torch.cuda.max_memory_reserved(device) / GIB}


def reset_peak(device="cuda"):
    torch.cuda.reset_peak_memory_stats(device)


def criterion_check(max_reserved_gib, mean_sec, crit):
    """Đánh giá E1 theo tiêu chí ghi trước (chỉ reserved + trung bình)."""
    ok = max_reserved_gib <= crit["max_reserved_gib"] and mean_sec <= crit["max_mean_sec_per_image"]
    return ok, (crit["option_if_pass"] if ok else crit["option_otherwise"])


def set_trainable(model, mode):
    """full: mọi tham số train; head_aux_only: chỉ head.* và aux*.* (khớp AUX_RE). Trả số tham số train."""
    assert mode in ("full", "head_aux_only"), mode
    for name, p in model.named_parameters():
        p.requires_grad_(mode == "full" or name.startswith("head.") or bool(AUX_RE.match(name)))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def capture_env(commands=None):
    """Chạy lệnh môi trường (nvidia-smi, chế độ nguồn); trả {tên: văn bản}. Không lỗi nếu lệnh không có."""
    commands = commands or {"nvidia-smi": ["nvidia-smi"], "powercfg /getactivescheme": ["powercfg", "/getactivescheme"]}
    out = {}
    for name, cmd in commands.items():
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            out[name] = (r.stdout + r.stderr).strip()
        except Exception as e:  # noqa: BLE001
            out[name] = f"KHÔNG CHẠY ĐƯỢC: {type(e).__name__}: {e}"
    try:
        import psutil
        b = psutil.sensors_battery()
        out["psutil.sensors_battery"] = "không đọc được" if b is None else f"percent={b.percent} power_plugged={b.power_plugged}"
    except Exception as e:  # noqa: BLE001
        out["psutil.sensors_battery"] = f"KHÔNG ĐỌC ĐƯỢC: {e}"
    return out
