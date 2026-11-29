"""Thiết lập chạy chung (setup_runtime được gọi bởi eval_model.py, adapt_bn.py, measure_cost.py), chọn thiết bị
(cuda_usable, require_device) và hàng rào VRAM.

setup_runtime: tắt TF32 (T4 trên Colab không có TF32; số đo/kết quả nhất quán giữa hai thiết bị),
cudnn.benchmark=False. deterministic tắt mặc định: torch.use_deterministic_algorithms(True) làm một số
phép CUDA lỗi (vd. backward của F.interpolate bilinear, dùng trong mạng) hoặc chậm, và cần biến môi trường
CUBLAS_WORKSPACE_CONFIG; chỉ bật khi có lý do và đã đo.

VramGuard: trên Windows/WDDM, vượt VRAM không gây OOM mà tràn sang RAM hệ thống (chậm hàng chục lần).
Guard so torch.cuda.max_memory_reserved() với ngưỡng, ném RuntimeError khi vượt.
"""
import torch

GIB = 2 ** 30


def setup_runtime(deterministic=False, log=None):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(deterministic)
    if deterministic:
        torch.use_deterministic_algorithms(True)
    flags = {"cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
             "matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
             "cudnn.benchmark": torch.backends.cudnn.benchmark,
             "cudnn.deterministic": torch.backends.cudnn.deterministic,
             "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    if log:
        log(f"runtime: {flags}")
    return flags


def cuda_usable():
    """CUDA dùng được khi torch.cuda.is_available() VÀ torch.cuda.device_count() > 0.

    Kiểm cả hai vì trên một số máy Windows, khi đặt CUDA_VISIBLE_DEVICES="" thì is_available() vẫn trả True
    trong khi device_count() là 0."""
    return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)


def require_device(requested):
    """requested: "cuda" hoặc "cpu" (từ config của lần chạy). Trả về requested nếu dùng được; nếu config yêu cầu
    cuda mà không dùng được thì DỪNG ngay (SystemExit) với thông báo nêu đã kiểm cả hai điều kiện."""
    if requested == "cuda" and not cuda_usable():
        raise SystemExit(
            "DỪNG: config yêu cầu device=cuda nhưng CUDA không dùng được "
            f"(đã kiểm cả hai: torch.cuda.is_available()={torch.cuda.is_available()}, "
            f"torch.cuda.device_count()={torch.cuda.device_count()}). "
            "Chạy `python -X utf8 scripts/check_env.py` để xem môi trường.")
    return requested


def _total_vram_gib(device=0):
    return torch.cuda.get_device_properties(device).total_memory / GIB


def _reserved_gib(device=0):
    return torch.cuda.max_memory_reserved(device) / GIB


class VramGuard:
    """guard.check(step) (step bắt đầu từ 1) sau mỗi bước. Kiểm ở mọi bước <= first_steps, rồi mỗi `every` bước.

    limit_gib=None -> 90% tổng VRAM. total_fn/reserved_fn thay được để test không cần GPU."""

    def __init__(self, limit_gib=None, first_steps=5, every=50, log=None,
                 total_fn=_total_vram_gib, reserved_fn=_reserved_gib, fraction=0.9):
        self.limit = float(limit_gib) if limit_gib is not None else fraction * total_fn()
        self.first_steps, self.every = int(first_steps), int(every)
        self.log, self.reserved_fn = log, reserved_fn
        if log:
            log(f"VramGuard: ngưỡng max_memory_reserved = {self.limit:.3f} GiB "
                f"(kiểm {self.first_steps} bước đầu, rồi mỗi {self.every} bước)")

    @classmethod
    def from_config(cls, runtime_cfg, log=None, **kw):
        return cls(runtime_cfg.get("vram_guard_gib"), runtime_cfg.get("vram_guard_first_steps", 5),
                   runtime_cfg.get("vram_guard_every", 50), log=log, **kw)

    def due(self, step):
        return step <= self.first_steps or (self.every > 0 and step % self.every == 0)

    def check(self, step):
        if not self.due(step):
            return None
        r = self.reserved_fn()
        if r > self.limit:
            msg = (f"vượt ngưỡng VRAM, có thể tràn sang RAM hệ thống: bước {step}, "
                   f"max_memory_reserved={r:.3f} GiB > {self.limit:.3f} GiB")
            if self.log:
                self.log(msg)
            raise RuntimeError(msg)
        return r


def sha256_file(path, chunk=1 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()
