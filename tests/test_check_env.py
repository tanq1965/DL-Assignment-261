import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_env as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_strip_local():
    assert C.strip_local("2.11.0+cu130") == "2.11.0" and C.strip_local("2.1.3") == "2.1.3"


def test_lock_file_has_six_direct_pins_without_local_suffix():
    py, pins = C.parse_lock()
    assert py == "3.13.0"
    assert set(pins) == {"torch", "numpy", "opencv-python-headless", "PyYAML", "pytest", "psutil"}
    assert pins["torch"] == "2.11.0" and "+" not in "".join(pins.values())


def test_requirements_cover_what_the_code_imports():
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for pkg in ("torch", "numpy", "opencv-python-headless", "pyyaml", "pytest", "psutil"):
        assert pkg in req, pkg
    for unused in ("torchvision", "pillow"):
        assert unused not in req, unused
    assert "<" not in req and "==" not in req  # không cận trên, không ghim


def test_rows_ok_mismatch_and_missing(monkeypatch):
    fake = {"torch": "2.11.0+cu130", "numpy": "9.9.9", "pytest": None}

    def fake_installed(name):
        return fake.get(name)
    monkeypatch.setattr(C, "installed_version", fake_installed)
    rows = {r[0]: r for r in C.package_rows({"torch": "2.11.0", "numpy": "2.1.3", "pytest": "9.0.2"})}
    assert rows["torch"][3] == "OK"       # hậu tố +cu130 bị bỏ khi so
    assert rows["numpy"][3] == "LỆCH"
    assert rows["pytest"][3] == "THIẾU" and rows["pytest"][2] is None


def test_installed_version_missing_package_returns_none():
    assert C.installed_version("khong-co-goi-nay-xyz") is None
    assert C.installed_version("pytest") == metadata.version("pytest")


def test_cuda_info_reports_both_conditions(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    info = C.cuda_info()
    assert info["is_available"] is True and info["device_count"] == 0 and info["name"] is None


def test_script_runs_on_cpu_without_data_and_exits_zero():
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / "check_env.py")], capture_output=True,
                       text=True, timeout=120, env=env, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "Python " in out and "torch" in out and "torch.cuda.is_available()=" in out and "torch.cuda.device_count()=" in out
    assert "dùng được=" in out


def test_script_reads_no_data_and_writes_no_files():
    src = (ROOT / "scripts" / "check_env.py").read_text(encoding="utf-8")
    for bad in ("load_paths", "start_run", "write_text", "open(", "paths_local"):
        assert bad not in src, bad


def test_main_does_not_crash_when_lock_file_is_missing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(C, "LOCK", tmp_path / "khong_co_requirements-lock.txt")
    C.main()  # không ném lỗi
    out = capsys.readouterr().out
    assert "không đọc được requirements-lock.txt:" in out and "bỏ qua so sánh phiên bản" in out
    assert "Python " in out and "CUDA: torch.cuda.is_available()=" in out
    assert "CẢNH BÁO: không đọc được requirements-lock.txt" in out
    assert "khác bản đã kiểm" not in out and "THIẾU" not in out  # không báo lệch giả khi không có lock
