"""Đọc file YAML cấu hình."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    with open(Path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_paths(name: str, root=None) -> dict:
    """Đọc configs/paths_<name>.yaml (name = 'local' | 'colab').

    Báo lỗi rõ ràng nếu thiếu file (paths_local.yaml không được Git theo dõi)."""
    root = Path(root) if root else ROOT
    p = root / "configs" / f"paths_{name}.yaml"
    if not p.exists():
        hint = ""
        if name == "local":
            hint = (" Hãy tạo bằng: cp configs/paths_local.example.yaml "
                    "configs/paths_local.yaml rồi sửa đường dẫn cho máy của bạn.")
        raise FileNotFoundError(f"Thiếu file cấu hình đường dẫn: {p}.{hint}")
    return load_config(p)
