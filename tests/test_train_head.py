"""Test cho scripts/train_head.py, scripts/run_grid.py, configs huấn luyện và model.finetuned của eval_model.py.
Không cần dữ liệu thật, GPU hay runs/."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_model as EM  # noqa: E402
import run_grid as RG  # noqa: E402
import train_head as TH  # noqa: E402
from src.data.acdc_dataset import TestSetAccessError  # noqa: E402
from src.engine import finetune as FT  # noqa: E402
from src.engine.config import load_config  # noqa: E402
from src.models.build import build_model  # noqa: E402

CFG = load_config(ROOT / "configs" / "base.yaml")


class Log:
    def __init__(self):
        self.lines = []

    def log(self, m):
        self.lines.append(m)


# ---------------------------------------------------------------- config huấn luyện (D-025)
@pytest.mark.parametrize("method", ["b2", "b3"])
def test_train_configs_follow_design(method):
    c = load_config(ROOT / "configs" / f"train_{method}.yaml")
    assert c["method"] == method and c["optimizer"] == "Adam" and c["weight_decay"] == 0
    assert c["lr_schedule"] == "poly" and c["poly_power"] == 0.9
    assert c["batch_size"] == 2 and c["dtype"] == "fp32" and c["epochs"] == 16
    assert c["eval_epochs"] == [4, 8, 12, 16] and c["num_workers"] == 2
    assert c["train_list"] == "splits/acdc_train.txt" and c["valid_list"] == "splits/acdc_valid.txt"
    assert c["loss"] == "ce_main_ignore" and c["expected_n_train"] == 1198 and c["expected_n_valid"] == 402
    assert c["overfit"]["steps"] == 300 and c["overfit"]["batch_size"] == 2
    assert c["overfit"]["loss_ratio_max"] == {"b2": 0.9, "b3": 0.2}[method]


def test_grid_config_d025_and_full():
    g = load_config(ROOT / "configs" / "train_grid_b2b3.yaml")
    assert g["methods"] == ["b2", "b3"] and g["lrs"] == [1e-3, 1e-4] and g["seeds"] == [0, 1, 2]
    assert g["mode"] in ("d025", "full") and g["lr_tie"] == 0.001
    assert g["config"] == {"b2": "configs/train_b2.yaml", "b3": "configs/train_b3.yaml"}


# ---------------------------------------------------------------- lưới chạy
def test_grid_runs_full_has_12_in_fixed_order():
    g = {"methods": ["b2", "b3"], "lrs": [1e-3, 1e-4], "seeds": [0, 1, 2]}
    runs = RG.grid_runs(g, "full")
    assert len(runs) == 12 and len(set(runs)) == 12
    assert runs[:6] == [("b2", 1e-3, 0), ("b2", 1e-3, 1), ("b2", 1e-3, 2), ("b2", 1e-4, 0), ("b2", 1e-4, 1), ("b2", 1e-4, 2)]
    assert runs == RG.grid_runs(g, "full")


def test_grid_runs_d025_phase1_is_seed0_both_lrs():
    g = {"methods": ["b2", "b3"], "lrs": [1e-3, 1e-4], "seeds": [0, 1, 2]}
    assert RG.grid_runs(g, "d025") == [("b2", 1e-3, 0), ("b2", 1e-4, 0), ("b3", 1e-3, 0), ("b3", 1e-4, 0)]


def test_choose_lr_best_and_tie_rule():
    assert RG.choose_lr({1e-3: 0.31, 1e-4: 0.30}) == 1e-3
    assert RG.choose_lr({1e-3: 0.30, 1e-4: 0.32}) == 1e-4
    assert RG.choose_lr({1e-3: 0.3009, 1e-4: 0.3000}) == 1e-4    # chênh 0,0009 <= 0,001: hoà, chọn LR nhỏ hơn
    assert RG.choose_lr({1e-3: 0.3000, 1e-4: 0.3009}) == 1e-4
    assert RG.choose_lr({1e-3: 0.3011, 1e-4: 0.3000}) == 1e-3    # chênh 0,0011 > 0,001


def _write_final(out, method, lr, seed, miou, gpu="GPU-A"):
    d = Path(out) / FT.run_id(method, lr, seed)
    d.mkdir(parents=True, exist_ok=True)
    (d / "final.json").write_text(json.dumps({"best_valid_miou": miou, "gpu": gpu, "done": True}), encoding="utf-8")


def test_run_status_new_resume_done(tmp_path):
    rid = FT.run_id("b2", 1e-3, 0)
    assert RG.run_status(tmp_path, rid) == "new"
    (tmp_path / rid).mkdir()
    (tmp_path / rid / "last.pt").write_bytes(b"x")
    assert RG.run_status(tmp_path, rid) == "resume"
    (tmp_path / rid / "final.json").write_text("{}", encoding="utf-8")
    assert RG.run_status(tmp_path, rid) == "done"


def test_phase2_waits_for_both_seed0_runs(tmp_path):
    g = {"methods": ["b2", "b3"], "lrs": [1e-3, 1e-4], "seeds": [0, 1, 2], "lr_tie": 0.001}
    lg = Log()
    _write_final(tmp_path, "b2", 1e-3, 0, 0.30)
    assert RG.phase2_runs(g, tmp_path, "b2", lg.log) == []       # chưa đủ seed 0 ở cả hai LR
    _write_final(tmp_path, "b2", 1e-4, 0, 0.32)
    runs = RG.phase2_runs(g, tmp_path, "b2", lg.log)
    assert runs == [("b2", 1e-4, 1), ("b2", 1e-4, 2)]
    assert any("1e-4" in l or "0.0001" in l for l in lg.lines)     # lựa chọn được ghi vào log


def test_same_machine_rule(tmp_path):
    # So theo TÊN GPU: hai phiên khác nhau có cùng loại GPU (ví dụ hai phiên Colab T4) được coi là cùng máy;
    # chấp nhận theo D-026 (3 seed của một phương pháp chạy cùng một loại máy).
    _write_final(tmp_path, "b2", 1e-3, 0, 0.30, gpu="GPU-A")
    RG.check_same_machine(tmp_path, "b2", "GPU-A")
    RG.check_same_machine(tmp_path, "b3", "GPU-B")               # phương pháp khác: không ràng buộc
    with pytest.raises(SystemExit):
        RG.check_same_machine(tmp_path, "b2", "GPU-B")


# ---------------------------------------------------------------- dữ liệu và guard
def test_build_dataset_missing_data_clear_error(tmp_path):
    lst = tmp_path / "l.txt"
    lst.write_text("rgb_anon/fog/train/GOPR0001/GOPR0001_frame_000001_rgb_anon.png\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        TH.build_dataset(tmp_path / "khong_co", lst, CFG["data"], "train", 0)
    assert "acdc_trainval_root" in str(e.value)


def test_build_dataset_blocks_test_set(tmp_path):
    lst = tmp_path / "l.txt"
    lst.write_text("rgb_anon/fog/val/GOPR0475/GOPR0475_frame_000001_rgb_anon.png\n", encoding="utf-8")
    (tmp_path / "rgb_anon").mkdir()
    with pytest.raises(TestSetAccessError):
        TH.build_dataset(tmp_path, lst, CFG["data"], "eval", 0)


def test_overfit_batch_indices_fixed_by_seed():
    a = TH.overfit_batch_indices(1198, 2, 0)
    assert a == TH.overfit_batch_indices(1198, 2, 0) and len(a) == 2 and len(set(a)) == 2
    assert all(0 <= i < 1198 for i in a) and a == sorted(a)


def test_runtime_versions_are_loaded_modules():
    import cv2
    import numpy
    v = TH.runtime_versions()
    assert v["torch"] == torch.__version__ and v["numpy"] == numpy.__version__ and v["cv2"] == cv2.__version__
    assert "platform" in v and "gpu" in v and "hostname" not in v


# ---------------------------------------------------------------- eval_model: model.finetuned
def _net():
    torch.manual_seed(0)
    net = build_model(19, "train", CFG["model"]["head_mid_chan"])
    net.aux_mode = "eval"
    return net.eval()


@pytest.mark.parametrize("method", ["b2", "b3"])
def test_eval_loads_finetuned_and_reports(tmp_path, method):
    src = _net()
    FT.select_trainable(src, method)
    with torch.no_grad():
        for n, p in src.named_parameters():
            if p.requires_grad:
                p.add_(0.5)
    state = FT.trainable_state(src, method)
    f = tmp_path / "best_params.pt"
    torch.save({"method": method, "state": state, "meta": {"run_id": FT.run_id(method, 1e-3, 0), "epoch": 8}}, f)
    net = _net()
    lg = Log()
    info = EM.maybe_load_finetuned(net, {"model": {"finetuned": str(f)}}, lg)
    sd = net.state_dict()
    assert all(torch.equal(sd[k], v) for k, v in state.items())
    assert info["method"] == method and info["run_id"] == FT.run_id(method, 1e-3, 0) and info["epoch"] == 8
    assert info["n_params"] == {"b2": 15_792, "b3": 300_307}[method]
    import hashlib
    assert info["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest() and info["path"] == str(f)


def test_eval_without_finetuned_returns_none():
    assert EM.maybe_load_finetuned(_net(), {"model": {}}, Log()) is None
    assert EM.maybe_load_finetuned(_net(), {}, Log()) is None


def test_eval_finetuned_wrong_keys_fails(tmp_path):
    src = _net()
    FT.select_trainable(src, "b2")
    state = FT.trainable_state(src, "b2")
    state.pop(next(iter(state)))
    f = tmp_path / "bad.pt"
    torch.save({"method": "b2", "state": state, "meta": {}}, f)
    with pytest.raises(RuntimeError):
        EM.maybe_load_finetuned(_net(), {"model": {"finetuned": str(f)}}, Log())
