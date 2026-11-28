"""Kiểm môi trường (không tham số, không đọc dữ liệu, không ghi file): in phiên bản Python/torch/numpy/OpenCV/PyYAML/psutil,
trạng thái CUDA (is_available và device_count), tên GPU và VRAM; so với bộ phiên bản đã kiểm trong
requirements-lock.txt (bỏ hậu tố +local khi so). Chỉ CẢNH BÁO khi lệch hoặc thiếu gói, KHÔNG từ chối chạy (mã thoát luôn 0).

  python -X utf8 scripts/check_env.py
"""
import platform
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements-lock.txt"
# tên gói pip (trong requirements-lock.txt) -> các tên phân phối thay thế có thể được cài thay
ALT_DISTS = {"opencv-python-headless": ["opencv-python-headless", "opencv-python"]}


def strip_local(version):
    """2.11.0+cu130 -> 2.11.0"""
    return str(version).split("+", 1)[0]


def parse_lock(path=None):
    """Trả về (python_đã_kiểm hoặc None, {tên_gói: phiên_bản_đã_kiểm}) từ requirements-lock.txt."""
    tested_python, pins = None, {}
    for line in Path(LOCK if path is None else path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("# tested-python:"):
            tested_python = line.split(":", 1)[1].strip()
        elif line and not line.startswith("#") and "==" in line:
            name, ver = line.split("==", 1)
            pins[name.strip()] = ver.split("#", 1)[0].strip()
    return tested_python, pins


def installed_version(name):
    """Phiên bản đang cài của gói pip `name`, hoặc None nếu thiếu."""
    for dist in ALT_DISTS.get(name, [name]):
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue
    return None


def package_rows(pins):
    """[(tên, đã kiểm, đang cài hoặc None, trạng thái)] với trạng thái OK | LỆCH | THIẾU."""
    rows = []
    for name, tested in pins.items():
        have = installed_version(name)
        if have is None:
            status = "THIẾU"
        elif strip_local(have) == strip_local(tested):
            status = "OK"
        else:
            status = "LỆCH"
        rows.append((name, tested, have, status))
    return rows


def cuda_info():
    import torch
    info = {"is_available": bool(torch.cuda.is_available()), "device_count": int(torch.cuda.device_count()),
            "torch_cuda": torch.version.cuda, "name": None, "vram_gib": None}
    if info["is_available"] and info["device_count"] > 0:
        info["name"] = torch.cuda.get_device_name(0)
        info["vram_gib"] = torch.cuda.get_device_properties(0).total_memory / 2**30
    return info


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    warnings = []
    lock_failed = False
    try:
        tested_python, pins = parse_lock()
    except Exception as e:  # noqa: BLE001  (thiếu file hoặc đọc lỗi: không sập, bỏ qua so sánh)
        tested_python, pins, lock_failed = None, {}, True
        warnings.append(f"không đọc được requirements-lock.txt: {e}; bỏ qua so sánh phiên bản")
    py = platform.python_version()
    print(f"Python {py} ({platform.system()} {platform.release()}); đã kiểm: {'-' if lock_failed else tested_python}")
    if tested_python and py != tested_python:
        warnings.append(f"Python {py} khác bản đã kiểm {tested_python}")
    if not lock_failed:
        print(f"{'gói':<26}{'đã kiểm':<16}{'đang cài':<18}trạng thái")
    for name, tested, have, status in package_rows(pins):
        print(f"{name:<26}{tested:<16}{(have or '-'):<18}{status}")
        if status == "THIẾU":
            warnings.append(f"thiếu gói {name} (đã kiểm {tested})")
        elif status == "LỆCH":
            warnings.append(f"{name} {have} khác bản đã kiểm {tested} (so không tính hậu tố +local)")
    try:
        info = cuda_info()
    except Exception as e:  # noqa: BLE001  (thiếu torch: đã báo ở bảng trên)
        print(f"CUDA: không kiểm được ({type(e).__name__}: {e})")
        info = None
    if info is not None:
        usable = info["is_available"] and info["device_count"] > 0
        print(f"CUDA: torch.cuda.is_available()={info['is_available']}; torch.cuda.device_count()={info['device_count']}; "
              f"CUDA của torch={info['torch_cuda']}; dùng được={usable}")
        if usable:
            print(f"GPU: {info['name']}; VRAM {info['vram_gib']:.2f} GiB")
        else:
            print("GPU: không dùng được; các script eval/adapt (device: cuda) sẽ dừng. Test đơn vị vẫn chạy được trên CPU.")
            if info["is_available"] != (info["device_count"] > 0):
                warnings.append("is_available() và device_count() mâu thuẫn nhau; mã coi CUDA là không dùng được")
    for w in warnings:
        print(f"CẢNH BÁO: {w}")
    print("Chỉ là cảnh báo, không từ chối chạy." if warnings else "Môi trường khớp bộ đã kiểm.")


if __name__ == "__main__":
    main()
