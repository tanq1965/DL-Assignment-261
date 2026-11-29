import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from src.engine.config import load_config
from src.engine.predict import resolve_eval_size
from src.engine.runtime import VramGuard, cuda_usable, require_device, setup_runtime

ROOT = Path(__file__).resolve().parents[1]


def test_resolve_eval_size():
    assert resolve_eval_size("native") is None
    assert resolve_eval_size([540, 960]) == [540, 960]
    assert resolve_eval_size((512, 1024)) == [512, 1024]
    for bad in (None, "Native", [540], [0, 960], [540.0, 960], "1080x1920"):
        with pytest.raises(ValueError):
            resolve_eval_size(bad)


def test_base_eval_size_native_maps_to_none():
    base = load_config(ROOT / "configs" / "base.yaml")
    assert base["data"]["eval_size"] == "native"
    assert resolve_eval_size(base["data"]["eval_size"]) is None
    rt = base["runtime"]
    assert rt["vram_guard_gib"] is None and rt["deterministic"] is False


def test_setup_runtime_flags():
    old = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32,
           torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    try:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        logs = []
        f = setup_runtime(log=logs.append)
        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.benchmark is False
        assert f["deterministic_algorithms"] is False and logs and "runtime" in logs[0]
    finally:
        (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32,
         torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = old


def test_vram_guard_default_90pct_and_schedule():
    vals = iter([1.0, 2.0, 3.5])
    logs = []
    g = VramGuard(None, first_steps=2, every=10, log=logs.append, total_fn=lambda: 4.0, reserved_fn=lambda: next(vals))
    assert g.limit == pytest.approx(3.6)
    assert g.check(1) == 1.0 and g.check(2) == 2.0
    assert g.check(3) is None and g.check(9) is None  # không đến hạn: không đọc reserved
    assert g.check(10) == 3.5


def test_vram_guard_raises_and_logs():
    logs = []
    g = VramGuard(3.0, first_steps=5, every=50, log=logs.append, total_fn=lambda: 1 / 0, reserved_fn=lambda: 3.2)
    with pytest.raises(RuntimeError, match="vượt ngưỡng VRAM, có thể tràn sang RAM hệ thống"):
        g.check(1)
    assert any("vượt ngưỡng VRAM" in l for l in logs)


def test_vram_guard_from_config():
    rt = load_config(ROOT / "configs" / "base.yaml")["runtime"]
    g = VramGuard.from_config(rt, total_fn=lambda: 4.0, reserved_fn=lambda: 0.0)
    assert g.limit == pytest.approx(3.6) and g.first_steps == 5 and g.every == 50


def test_env_lines_cpu_only_does_not_init_cuda():
    code = ("import os, sys; sys.path.insert(0, os.environ['REPO_ROOT']); import torch; "
            "from src.engine.sysinfo import env_lines; "
            "l = env_lines(gpu=False); print(torch.cuda.is_initialized()); print(l[-1])")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8", "REPO_ROOT": str(ROOT)}, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    out = r.stdout.splitlines()
    assert out[0] == "False" and "không truy vấn" in out[1]


def test_sysinfo_no_stale_label():
    src = (ROOT / "src" / "engine" / "sysinfo.py").read_text(encoding="utf-8")
    assert "CHỈ in thông tin, không dùng" not in src


def test_measure_script_uses_runtime_and_data_warn():
    src = (ROOT / "scripts" / "measure_cost.py").read_text(encoding="utf-8")
    assert "setup_runtime(" in src and "env_lines(gpu=use_cuda)" in src
    assert 'warn_spread(lg, f"data' in src


# ---- chọn thiết bị dùng chung ----
@pytest.mark.parametrize("avail,count,usable", [(True, 1, True), (True, 0, False), (False, 0, False), (False, 1, False)])
def test_cuda_usable_needs_both_conditions(monkeypatch, avail, count, usable):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: avail)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    assert cuda_usable() is usable


@pytest.mark.parametrize("avail,count", [(True, 0), (False, 0)])
def test_require_device_stops_when_cuda_unusable(monkeypatch, avail, count):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: avail)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    with pytest.raises(SystemExit) as e:
        require_device("cuda")
    msg = str(e.value)
    assert "is_available()=%s" % avail in msg and "device_count()=%d" % count in msg and "scripts/check_env.py" in msg
    assert require_device("cpu") == "cpu"  # yêu cầu cpu luôn qua


def test_require_device_passes_when_cuda_usable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert require_device("cuda") == "cuda"


def test_scripts_use_shared_device_check():
    for rel in ("scripts/eval_model.py", "scripts/adapt_bn.py", "scripts/measure_cost.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "require_device(" in src and "torch.cuda.is_available()" not in src, rel
    assert "cuda_usable()" in (ROOT / "src" / "engine" / "sysinfo.py").read_text(encoding="utf-8")
