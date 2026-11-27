"""Thông tin môi trường (chỉ in, không chạy tính toán nào trên GPU)."""
import os

import torch


def env_lines():
    lines = [f"torch {torch.__version__}; luồng CPU torch={torch.get_num_threads()}; CPU logic={os.cpu_count()}"]
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        lines.append(f"GPU (CHỈ in thông tin, không dùng): {torch.cuda.get_device_name(0)}; "
                     f"VRAM {p.total_memory / 2**30:.2f} GiB; CUDA của torch {torch.version.cuda}")
    else:
        lines.append(f"Không có GPU CUDA; CUDA của torch {torch.version.cuda}")
    return lines
