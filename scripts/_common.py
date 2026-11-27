"""Hàm dùng chung cho các script kiểm tra (đường dẫn, danh sách data_sample, log)."""
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.config import load_config, load_paths  # noqa: E402
from src.engine.logger import RunLogger  # noqa: E402


def setup_utf8():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def sample_relpaths(sample_dir):
    return sorted(p.relative_to(sample_dir).as_posix() for p in (Path(sample_dir) / "rgb_anon").rglob("*.png"))


def write_sample_list(sample_dir, out):
    rel = sample_relpaths(sample_dir)
    Path(out).write_text("\n".join(rel) + "\n", encoding="utf-8", newline="\n")
    return rel


def start_run(name, config_path, seed, extra_configs=()):
    paths = load_paths("local")
    runs = ROOT / paths["runs_dir"]
    lg = RunLogger(runs, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}", config_path, seed)
    for c in extra_configs:
        shutil.copyfile(c, lg.dir / Path(c).name)
    return lg, paths
