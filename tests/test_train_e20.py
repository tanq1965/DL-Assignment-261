"""Lưới 20 epoch (LR 1e-3, seed 0, 1, 2) ghi vào thư mục con riêng (out_subdir), không đụng các run 16 epoch.
Không cần dữ liệu thật, GPU, checkpoint hay runs/."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_grid as RG  # noqa: E402
import train_head as TH  # noqa: E402
from src.engine import finetune as FT  # noqa: E402
from src.engine.config import load_config  # noqa: E402

E20_GRID = ROOT / "configs" / "train_grid_b2b3_e20.yaml"
OLD_GRID = ROOT / "configs" / "train_grid_b2b3.yaml"
SIX_RUNS = [("b2", 1e-3, 0), ("b2", 1e-3, 1), ("b2", 1e-3, 2), ("b3", 1e-3, 0), ("b3", 1e-3, 1), ("b3", 1e-3, 2)]


# ---------------------------------------------------------------- (1) config
@pytest.mark.parametrize("method", ["b2", "b3"])
def test_e20_configs_only_epochs_differ(method):
    old = load_config(ROOT / "configs" / f"train_{method}.yaml")
    new = load_config(ROOT / "configs" / f"train_{method}_e20.yaml")
    assert new["epochs"] == 20 and new["eval_epochs"] == [4, 8, 12, 16, 20]
    rest = lambda c: {k: v for k, v in c.items() if k not in ("epochs", "eval_epochs")}  # noqa: E731
    assert rest(new) == rest(old)
    assert old["epochs"] == 16 and old["eval_epochs"] == [4, 8, 12, 16]


def test_e20_max_iters():
    assert FT.max_iters(20, 1198, 2) == 20 * 599 == 11980


# ---------------------------------------------------------------- (2) lưới
def test_e20_grid_six_runs_fixed_order():
    g = load_config(E20_GRID)
    assert g["mode"] == "full" and g["methods"] == ["b2", "b3"] and g["lrs"] == [1e-3] and g["seeds"] == [0, 1, 2]
    assert g["out_subdir"] == "e20" and g["lr_tie"] == 0.001
    assert g["config"] == {"b2": "configs/train_b2_e20.yaml", "b3": "configs/train_b3_e20.yaml"}
    assert RG.grid_runs(g, "full") == SIX_RUNS


# ---------------------------------------------------------------- (3) tách khỏi run 16 epoch
def test_out_subdir_isolated_from_16_epoch_runs(tmp_path):
    rid = FT.run_id("b2", 1e-3, 0)
    (tmp_path / rid).mkdir()
    (tmp_path / rid / "final.json").write_text(json.dumps({"best_valid_miou": 0.4, "done": True}), encoding="utf-8")
    g = load_config(E20_GRID)
    out = RG.grid_out_dir(tmp_path, g)
    assert out == tmp_path / "e20"
    assert RG.run_status(tmp_path, rid) == "done" and RG.run_status(out, rid) == "new"
    assert TH.run_dir_for(tmp_path, "b2", 1e-3, 0, "e20") == tmp_path / "e20" / "b2_lr1e-3_s0"
    assert not (tmp_path / "e20").exists()                      # tính đường dẫn không tạo thư mục


@pytest.mark.parametrize("bad", ["", ".", "..", "../x", "a/b", "a\\b", "C:x", "<abs>"])
def test_out_subdir_rejects_unsafe_values(tmp_path, bad):
    value = str(tmp_path.resolve()) if bad == "<abs>" else bad
    with pytest.raises(ValueError):
        TH.run_dir_for(tmp_path, "b2", 1e-3, 0, value)
    with pytest.raises(ValueError):
        RG.grid_out_dir(tmp_path, {"out_subdir": value})


def test_out_subdir_valid_value(tmp_path):
    assert RG.grid_out_dir(tmp_path, {"out_subdir": "e20"}) == tmp_path / "e20"


# ---------------------------------------------------------------- (4) không có out_subdir: như cũ
def test_no_out_subdir_behaves_as_before(tmp_path):
    assert RG.grid_out_dir(tmp_path, {}) == tmp_path
    assert RG.grid_out_dir(tmp_path, load_config(OLD_GRID)) == tmp_path
    assert TH.run_dir_for(tmp_path, "b2", 1e-3, 0) == tmp_path / "b2_lr1e-3_s0"
    assert TH.run_dir_for(tmp_path, "b3", 1e-4, 2, None) == tmp_path / "b3_lr1e-4_s2"


# ---------------------------------------------------------------- (b) run_training THẬT truyền đúng out_dir
class FakeLog:
    def log(self, m):
        pass

    def save_metrics(self, m):
        self.metrics = m


class FakeDataset:
    def __init__(self, n):
        self.n = n
        self.rgb_paths = [f"x{i}" for i in range(n)]

    def __len__(self):
        return self.n


@pytest.mark.parametrize("out_subdir,parts", [("e20", ("e20", "b2_lr1e-3_s0")), (None, ("b2_lr1e-3_s0",))])
def test_run_training_passes_out_dir(tmp_path, monkeypatch, out_subdir, parts):
    ac = load_config(ROOT / "configs" / "train_b2_e20.yaml")
    cfg = load_config(ROOT / "configs" / "base.yaml")
    paths = {"train_out_dir": str(tmp_path), "acdc_trainval_root": str(tmp_path), "pretrained_ckpt": "x.pth"}
    # _setup nạp checkpoint và ghi runs/ nên được thay bằng bản giả
    monkeypatch.setattr(TH, "_setup", lambda config_path, lr, seed, name_fn:
                        (ac, cfg, FakeLog(), paths, "cpu", object(), 1e-3, 0, {"gpu": "cpu-test"}))
    monkeypatch.setattr(TH, "build_dataset", lambda root, lst, data_cfg, mode, seed:
                        FakeDataset(ac["expected_n_train"] if mode == "train" else ac["expected_n_valid"]))
    seen = {}

    def fake_loop(net, method, train_ds, out_dir, evaluate, **kw):
        seen["out_dir"], seen["epochs"], seen["eval_epochs"] = out_dir, kw["epochs"], kw["eval_epochs"]
        return {"done": True}
    monkeypatch.setattr(FT, "train_loop", fake_loop)
    TH.run_training(ROOT / "configs" / "train_b2_e20.yaml", lr=1e-3, seed=0, out_subdir=out_subdir)
    assert seen["out_dir"] == tmp_path.joinpath(*parts)
    assert seen["epochs"] == 20 and seen["eval_epochs"] == [4, 8, 12, 16, 20]


# ---------------------------------------------------------------- (5) run_grid truyền out_subdir cho cả 6 run
@pytest.mark.parametrize("grid,expected_subdir", [(E20_GRID, "e20"), (OLD_GRID, None)])
def test_run_grid_passes_out_subdir_to_training(tmp_path, monkeypatch, capsys, grid, expected_subdir):
    import src.engine.config as C
    monkeypatch.setattr(C, "load_paths", lambda name, root=None: {"train_out_dir": str(tmp_path)})
    monkeypatch.setattr(TH, "runtime_versions", lambda: {"gpu": "cpu-test"})
    calls = []
    monkeypatch.setattr(TH, "run_training", lambda config_path, lr=None, seed=None, out_subdir=None:
                        calls.append((Path(config_path).name, lr, seed, out_subdir)))
    monkeypatch.setattr(sys, "argv", ["run_grid.py", "--grid", str(grid)])
    RG.main()
    assert len(calls) == (6 if expected_subdir else 12)
    assert all(c[3] == expected_subdir for c in calls)
    if expected_subdir:
        assert [c[0] for c in calls] == ["train_b2_e20.yaml"] * 3 + ["train_b3_e20.yaml"] * 3
        assert [(c[1], c[2]) for c in calls] == [(1e-3, 0), (1e-3, 1), (1e-3, 2)] * 2
