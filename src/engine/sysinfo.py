"""Thông tin môi trường (chỉ đọc, không chạy tính toán). gpu=False: không truy vấn GPU, nên không khởi tạo CUDA runtime
(get_device_properties khởi tạo CUDA)."""
import os

import torch

from src.engine.runtime import cuda_usable


def env_lines(gpu=True):
    lines = [f"torch {torch.__version__}; luồng CPU torch={torch.get_num_threads()}; CPU logic={os.cpu_count()}"]
    if not gpu:
        lines.append("GPU: không truy vấn (phần chạy chỉ CPU, để không khởi tạo CUDA)")
    elif cuda_usable():
        p = torch.cuda.get_device_properties(0)
        lines.append(f"GPU: {torch.cuda.get_device_name(0)}; "
                     f"VRAM {p.total_memory / 2**30:.2f} GiB; CUDA của torch {torch.version.cuda}")
    else:
        lines.append(f"Không có GPU CUDA; CUDA của torch {torch.version.cuda}")
    return lines
