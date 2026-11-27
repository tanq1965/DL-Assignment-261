import ast
import sys
from pathlib import Path

import pytest
import torch

from src.engine import measure as M
from src.engine.config import load_config
from src.models.build import build_model

ROOT = Path(__file__).resolve().parents[1]


def test_timed_cpu_positive():
    out, t = M.timed(lambda: sum(range(1000)), "cpu")
    assert out == sum(range(1000)) and t > 0


def test_guarded_oom_and_cleanup(monkeypatch):
    called = []
    monkeypatch.setattr(M, "cleanup", lambda d="cpu": called.append(d))

    def boom():
        raise torch.cuda.OutOfMemoryError("fake")
    assert M.guarded(boom, "cuda") == "OOM" and called == ["cuda"]
    assert M.guarded(lambda: 5, "cuda") == 5 and called == ["cuda", "cuda"]
    with pytest.raises(ValueError):  # lỗi khác không bị nuốt
        M.guarded(lambda: (_ for _ in ()).throw(ValueError("x")), "cpu")


def test_summarize():
    s = M.summarize([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and s["min"] == 1.0 and s["max"] == 3.0 and s["ratio_max_min"] == 3.0


def test_set_trainable_head_aux_only():
    net = build_model(19, "train", 256)
    n = M.set_trainable(net, "head_aux_only")
    want = {k for k, _ in net.named_parameters() if k.startswith("head.") or k.split(".")[0] in ("aux2", "aux3", "aux4", "aux5_4")}
    got = {k for k, p in net.named_parameters() if p.requires_grad}
    assert got == want and 0 < n < sum(p.numel() for p in net.parameters())
    assert n == sum(p.numel() for k, p in net.named_parameters() if k in want)
    assert not any(p.requires_grad for k, p in net.named_parameters() if k.startswith(("detail.", "segment.", "bga.")))
    assert net.training  # BN của phần đông băng vẫn ở chế độ train (không gọi .eval())
    assert M.set_trainable(net, "full") == sum(p.numel() for p in net.parameters())


def test_config_keys_and_criterion():
    mc = load_config(ROOT / "configs" / "measure.yaml")
    e = mc["eval"]
    assert set(e["options"]) == {"E1", "E2", "E3", "E4"} and e["excluded"] == ["E2"]
    assert e["warmup"] == 3 and e["n_images_gpu"] == 12 and e["n_images_cpu"] == 3
    assert mc["train"]["batch_sizes"] == [2, 4, 8] and mc["train"]["configs"] == ["full", "head_aux_only"]
    assert mc["train"]["warmup_steps"] == 3 and mc["train"]["measure_steps"] == 10
    assert mc["data"]["num_workers"] == [0, 2] and mc["data"]["measure_batches"] >= 10
    crit = e["criterion"]
    assert crit["max_reserved_gib"] == 3.0 and crit["max_mean_sec_per_image"] == 1.0
    assert M.criterion_check(3.0, 1.0, crit) == (True, "E1")
    assert M.criterion_check(3.01, 0.5, crit) == (False, "E4")
    assert M.criterion_check(2.0, 1.01, crit) == (False, "E4")
    base = load_config(ROOT / "configs" / "base.yaml")
    assert base["data"]["eval_size"] == "native"  # đã chốt: kích thước gốc, làm tròn bội 32
    assert list(mc["train"]["crop"]) == list(base["data"]["crop_size"])


def test_net_input_sizes():
    mc = load_config(ROOT / "configs" / "measure.yaml")["eval"]["options"]
    got = {k: M.net_input_size(v["input_size"], [1080, 1920]) for k, v in mc.items()}
    assert got == {"E1": [1088, 1920], "E2": [1024, 2048], "E3": [512, 1024], "E4": [544, 960]}


def test_capture_env_tolerates_missing():
    r = M.capture_env({"fake": ["khong-ton-tai-lenh-xyz"]})
    assert "KHÔNG CHẠY ĐƯỢC" in r["fake"]


def test_script_parses_and_part_data_is_cpu_only():
    src = (ROOT / "scripts" / "measure_cost.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "part_data")
    body = ast.get_source_segment(src, fn)
    assert "cuda" not in body.replace("cuda_initialized", "").replace("torch.cuda.is_initialized()", "")
