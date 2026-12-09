"""Lưới dò LR 20 epoch (1e-3, 3e-3, 1e-2) dùng chung thư mục e20 với lưới một LR, và hành vi chọn LR khi có nan.
Không cần dữ liệu thật, GPU, checkpoint hay runs/."""
import json
import math
import statistics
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
LR_GRID = ROOT / "configs" / "train_grid_b2b3_e20_lr.yaml"
LRS = [1e-3, 3e-3, 1e-2]
SEEDS = [0, 1, 2]
NAN = float("nan")


def _final(out, method, lr, seed, miou):
    d = Path(out) / FT.run_id(method, lr, seed)
    d.mkdir(parents=True, exist_ok=True)
    (d / "final.json").write_text(json.dumps({"best_valid_miou": miou, "done": True}), encoding="utf-8")


# ---------------------------------------------------------------- config lưới
def test_lr_grid_equals_e20_grid_except_lrs():
    old, new = load_config(E20_GRID), load_config(LR_GRID)
    assert new["lrs"] == LRS and old["lrs"] == [1e-3]
    rest = lambda g: {k: v for k, v in g.items() if k != "lrs"}  # noqa: E731
    assert rest(new) == rest(old)


def test_lr_grid_18_runs_fixed_order():
    expected = [(m, lr, s) for m in ("b2", "b3") for lr in LRS for s in SEEDS]
    assert len(expected) == 18 and RG.grid_runs(load_config(LR_GRID), "full") == expected


def test_new_lr_run_ids():
    assert FT.run_id("b2", 3e-3, 0) == "b2_lr3e-3_s0" and FT.run_id("b3", 1e-2, 2) == "b3_lr1e-2_s2"
    ids = [FT.run_id(m, lr, s) for m in ("b2", "b3") for lr in LRS for s in SEEDS]
    assert len(set(ids)) == 18


def test_dry_run_reuses_the_six_finished_runs(tmp_path, monkeypatch, capsys):
    import src.engine.config as C
    for m in ("b2", "b3"):
        for s in SEEDS:
            _final(tmp_path / "e20", m, 1e-3, s, 0.4)
    monkeypatch.setattr(C, "load_paths", lambda name, root=None: {"train_out_dir": str(tmp_path)})
    monkeypatch.setattr(TH, "runtime_versions", lambda: {"gpu": "cpu-test"})
    monkeypatch.setattr(TH, "run_training", lambda *a, **k: pytest.fail("dry-run không được huấn luyện"))
    monkeypatch.setattr(sys, "argv", ["run_grid.py", "--grid", str(LR_GRID), "--dry-run"])
    RG.main()
    rows = dict(line.strip().split(": ") for line in capsys.readouterr().out.splitlines() if line.startswith("  "))
    assert len(rows) == 18
    assert {k for k, v in rows.items() if v == "done"} == {FT.run_id(m, 1e-3, s) for m in ("b2", "b3") for s in SEEDS}
    assert sum(v == "new" for v in rows.values()) == 12


# ---------------------------------------------------------------- chọn LR với 3 LR (mIoU theo thứ tự LRS)
@pytest.mark.parametrize("mious,chosen", [
    ((0.4700, 0.4800, 0.4900), 1e-2),     # LR lớn nhất cao nhất, cách xa
    ((0.4700, 0.4895, 0.4900), 3e-3),     # lớn nhất hơn giữa <= 0,001
    ((0.4895, 0.4900, 0.4700), 1e-3),     # giữa và nhỏ nhất hoà, cả hai cao hơn lớn nhất
    ((0.4882, 0.4891, 0.4900), 3e-3),     # không bắc cầu: nhỏ nhất cách mức tốt nhất 0,0018
])
def test_choose_lr_three_lrs(mious, chosen):
    assert RG.choose_lr(dict(zip(LRS, mious)), 0.001) == chosen


def test_summarize_three_lrs_mean_std_ddof1(tmp_path):
    values = {1e-3: [0.47, 0.48, 0.475], 3e-3: [0.49, 0.50, 0.48], 1e-2: [0.40, 0.46, 0.43]}
    for lr, v in values.items():
        for s in SEEDS:
            _final(tmp_path, "b2", lr, s, v[s])
    r = RG.summarize(tmp_path, "b2", LRS, SEEDS, 0.001)
    assert r["ddof"] == 1 and r["missing"] == [] and r["chosen_lr"] == 3e-3
    for lr, v in values.items():
        assert r["per_lr"][lr]["mean"] == pytest.approx(statistics.fmean(v))
        assert r["per_lr"][lr]["std"] == pytest.approx(statistics.stdev(v))


# ---------------------------------------------------------------- nan: LR có nan bị loại, LR khác vẫn được chọn đúng
def _best_other(nan_lr):
    """mIoU hữu hạn: 1e-3 = 0,47; 3e-3 = 0,48; 1e-2 = 0,49. Trả LR đúng khi nan_lr bị loại."""
    base = {1e-3: 0.47, 3e-3: 0.48, 1e-2: 0.49}
    return base, max((lr for lr in base if lr != nan_lr), key=base.get)


@pytest.mark.parametrize("nan_lr", LRS)
def test_choose_lr_excludes_nan(nan_lr):
    base, expected = _best_other(nan_lr)
    for bad in (NAN, None, math.inf):                       # None hoặc không hữu hạn đều bị loại
        assert RG.choose_lr({**base, nan_lr: bad}, 0.001) == expected
        assert RG.choose_lr({lr: bad for lr in LRS}, 0.001) is None


@pytest.mark.parametrize("nan_lr", LRS)
def test_summarize_excludes_lr_with_one_nan_seed(tmp_path, nan_lr):
    base, expected = _best_other(nan_lr)
    for lr in LRS:
        for s in SEEDS:
            _final(tmp_path, "b2", lr, s, NAN if (lr == nan_lr and s == 1) else base[lr])
    r = RG.summarize(tmp_path, "b2", LRS, SEEDS, 0.001)
    bad = r["per_lr"][nan_lr]
    assert bad["mean"] is None and bad["std"] is None
    assert bad["mious"] == [base[nan_lr], None, base[nan_lr]] and bad["n"] == 3
    assert r["chosen_lr"] == expected and r["missing"] == []
    json.dumps(r, allow_nan=False)                          # output phải là JSON chuẩn
    for lr in LRS:
        if lr != nan_lr:
            assert r["per_lr"][lr]["mean"] == pytest.approx(base[lr]) and r["per_lr"][lr]["std"] == pytest.approx(0.0)
