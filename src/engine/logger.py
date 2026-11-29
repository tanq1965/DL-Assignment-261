"""Ghi log của một lần chạy vào runs/<tên-chạy>/: config.yaml, log.txt, metrics.json."""
import json
import shutil
import time
from pathlib import Path


class RunLogger:
    def __init__(self, runs_dir, run_name, config_path, seed=None):
        self.dir = Path(runs_dir) / run_name
        self.dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(config_path, self.dir / "config.yaml")
        self.log_path = self.dir / "log.txt"
        self.metrics_path = self.dir / "metrics.json"
        self.log(f"run={run_name} config={Path(config_path).name}")
        if seed is not None:
            self.log(f"seed={seed}")

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save_metrics(self, metrics: dict) -> None:
        with open(self.metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
