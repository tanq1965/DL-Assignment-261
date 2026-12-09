"""Test cho scripts/summarize_b1b2b3.py: gom metrics.json của eval_p1 (B1/B2/B3) thành JSON + bảng markdown.
Dữ liệu giả hoàn toàn (tmp_path): không cần runs/ thật, GPU hay dữ liệu ảnh. Số trong output phải là số đọc từ file."""
import json
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import summarize_b1b2b3 as S  # noqa: E402

CLASSES = ["road", "sidewalk", "car"]
CONDS = ["fog", "night", "rain", "snow"]
B2_IDS = [f"b2_lr3e-3_s{s}" for s in range(3)]
B3_IDS = [f"b3_lr1e-3_s{s}" for s in range(3)]
ALL_IDS = ["b1_adabn_exact"] + B2_IDS + B3_IDS
BANNED = ["nguyên nhân", "là do", "gây ra", "dẫn đến", "nhờ"]


def fake_metrics(base, cond=True, n=10):
    m = {"dataset": "acdc_valid", "n_images": n, "miou": base, "pixel_acc": base + 0.1,
         "iou": {c: base + 0.01 * i for i, c in enumerate(CLASSES)}, "total_sec": 1.5, "allow_test": False}
    if cond:
        m["per_condition"] = {c: {"n_images": 2, "miou": base + 0.02 * i, "iou": {k: 0.5 for k in CLASSES}}
                              for i, c in enumerate(CONDS)}
    return m


def put_run(runs, ds, rid, base, ts="20261209_120000", cond=True):
    d = runs / f"{ds}_{rid}_{ts}"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps(fake_metrics(base, cond)), encoding="utf-8")
    return d / "metrics.json"


def base_of(rid):
    return {"b1_adabn_exact": 0.30, "b2_lr3e-3_s0": 0.40, "b2_lr3e-3_s1": 0.42, "b2_lr3e-3_s2": 0.44,
            "b3_lr1e-3_s0": 0.35, "b3_lr1e-3_s1": 0.36, "b3_lr1e-3_s2": 0.37}[rid]


@pytest.fixture()
def runs(tmp_path):
    r = tmp_path / "runs"
    for ds in ("valid", "test406", "testclean267", "cityscapes"):
        for rid in ALL_IDS:
            put_run(r, ds, rid, base_of(rid), cond=(ds != "cityscapes"))
    return r


def test_find_run_exact_and_missing(tmp_path):
    r = tmp_path / "runs"
    p = put_run(r, "valid", "b2_lr3e-3_s0", 0.4)
    put_run(r, "valid", "b2_lr3e-3_s01", 0.9)              # id khác chỉ trùng tiền tố
    assert S.find_run(r, "valid", "b2_lr3e-3_s0") == p
    assert S.find_run(r, "valid", "b2_lr3e-3_s2") is None
    assert S.find_run(r, "test406", "b2_lr3e-3_s0") is None


def test_find_run_duplicate_is_error(tmp_path):
    r = tmp_path / "runs"
    put_run(r, "valid", "b1_adabn_exact", 0.3, ts="20261209_120000")
    put_run(r, "valid", "b1_adabn_exact", 0.3, ts="20261209_130000")
    with pytest.raises(ValueError):
        S.find_run(r, "valid", "b1_adabn_exact")


def test_aggregate_mean_std_ddof1_and_none_handling():
    a = S.aggregate([0.40, 0.42, 0.44])
    assert a["mean"] == statistics.fmean([0.40, 0.42, 0.44]) and a["std"] == statistics.stdev([0.40, 0.42, 0.44])
    assert S.aggregate([0.3]) == {"values": [0.3], "mean": 0.3, "std": None}
    assert S.aggregate([0.3, None])["mean"] is None and S.aggregate([])["mean"] is None


def test_dataset_summary_values_come_from_files(runs):
    ds = S.dataset_summary(runs, "valid", {"b1": ["b1_adabn_exact"], "b2": B2_IDS, "b3": B3_IDS})
    assert ds["missing"] == []
    r = ds["runs"]["b2_lr3e-3_s1"]
    assert r["miou"] == 0.42 and r["pixel_acc"] == 0.42 + 0.1 and r["per_condition"]["night"] == 0.42 + 0.02
    assert r["path"].endswith("valid_b2_lr3e-3_s1_20261209_120000/metrics.json")
    g = ds["groups"]["b2"]
    assert g["miou"]["values"] == [0.40, 0.42, 0.44] and g["miou"]["std"] == statistics.stdev([0.40, 0.42, 0.44])
    assert g["iou"]["car"]["mean"] == statistics.fmean([0.40 + 0.02, 0.42 + 0.02, 0.44 + 0.02])
    assert g["per_condition"]["snow"]["mean"] == statistics.fmean([0.40 + 0.06, 0.42 + 0.06, 0.44 + 0.06])
    assert ds["groups"]["b1"]["miou"]["std"] is None and ds["groups"]["b1"]["miou"]["mean"] == 0.30


def test_missing_run_is_reported_and_blocks_mean(runs):
    for p in runs.glob("test406_b3_lr1e-3_s2_*"):
        (p / "metrics.json").unlink()
        p.rmdir()
    ds = S.dataset_summary(runs, "test406", {"b1": ["b1_adabn_exact"], "b2": B2_IDS, "b3": B3_IDS})
    assert ds["missing"] == ["b3_lr1e-3_s2"] and ds["runs"]["b3_lr1e-3_s2"] is None
    assert ds["groups"]["b3"]["miou"]["mean"] is None and ds["groups"]["b2"]["miou"]["mean"] is not None


def test_cityscapes_has_no_per_condition(runs):
    ds = S.dataset_summary(runs, "cityscapes", {"b1": ["b1_adabn_exact"], "b2": B2_IDS, "b3": B3_IDS})
    assert ds["runs"]["b2_lr3e-3_s0"]["per_condition"] is None
    md = S.render_dataset(ds, "cityscapes")
    assert "fog" not in md and "mIoU" in md


def test_markdown_rows_have_source_paths_and_percent_format(runs):
    ds = S.dataset_summary(runs, "valid", {"b1": ["b1_adabn_exact"], "b2": B2_IDS, "b3": B3_IDS})
    md = S.render_dataset(ds, "valid")
    for rid in ALL_IDS:
        assert f"valid_{rid}_20261209_120000/metrics.json" in md
    assert "40.00" in md and "42.00" in md                                  # từng seed, đơn vị %
    mean, std = 100 * statistics.fmean([0.40, 0.42, 0.44]), 100 * statistics.stdev([0.40, 0.42, 0.44])
    assert f"{mean:.2f} ± {std:.2f}" in md
    assert "road" in md and "car" in md                                     # bảng IoU theo lớp


def write_grid(tmp_path, name, lrs, out_subdir=None, tie=0.001):
    lines = ["mode: full", "methods: [b2, b3]", f"lrs: [{', '.join(str(x) for x in lrs)}]", "seeds: [0, 1, 2]",
             f"lr_tie: {tie}"]
    if out_subdir:
        lines.append(f"out_subdir: {out_subdir}")
    lines += ["config:", "  b2: configs/train_b2_e20.yaml", "  b3: configs/train_b3_e20.yaml"]
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def put_final(out, method, lr, seed, miou, **extra):
    from src.engine import finetune as FT
    rid = FT.run_id(method, lr, seed)
    d = out / rid
    d.mkdir(parents=True, exist_ok=True)
    (d / "final.json").write_text(json.dumps({"done": True, "method": method, "lr": lr, "seed": seed, "epochs": 20,
                                              "batch_size": 2, "steps": 11980, "best_valid_miou": miou,
                                              "gpu": "GPU giả", **extra}), encoding="utf-8")
    return rid


def test_lr_selection_uses_run_grid_rule_and_reports_tie(tmp_path):
    train_out = tmp_path / "train_out"
    grid = write_grid(tmp_path, "g.yaml", [1e-3, 3e-3, 1e-2], out_subdir="e20")
    means = {("b2", 1e-3): 0.47, ("b2", 3e-3): 0.49, ("b2", 1e-2): 0.48,
             ("b3", 1e-3): 0.3709, ("b3", 3e-3): 0.3712, ("b3", 1e-2): 0.3718}      # b3: chênh 0.0009 <= 0.001
    for (m, lr), v in means.items():
        for s, d in enumerate((-0.001, 0.0, 0.001)):
            put_final(train_out / "e20", m, lr, s, v + d)
    sel = S.lr_selection(train_out, grid)
    assert sel["b2"]["chosen_lr"] == 3e-3 and sel["b3"]["chosen_lr"] == 1e-3
    assert sel["b3"]["best_lr"] == 1e-2 and sel["b3"]["tie_used"] is True
    assert sel["b2"]["tie_used"] is False
    assert sel["b3"]["per_lr"][1e-3]["n"] == 3 and sel["b3"]["per_lr"][1e-3]["std"] is not None
    assert sel["b3"]["gap_best_minus_chosen"] == pytest.approx(0.3718 - 0.3709)


def test_lr_selection_missing_run_gives_no_choice(tmp_path):
    train_out = tmp_path / "train_out"
    grid = write_grid(tmp_path, "g.yaml", [1e-3], out_subdir="e20")
    for s in (0, 1):
        put_final(train_out / "e20", "b2", 1e-3, s, 0.4)
    sel = S.lr_selection(train_out, grid)
    assert sel["b2"]["chosen_lr"] is None and sel["b2"]["missing"]


def write_train_log(runs, rid, calls, e20=True, ts="20261209_010000"):
    d = runs / f"train_{rid}_{ts}"
    d.mkdir(parents=True)
    sub = "e20\\" if e20 else ""
    lines = [f"[2026-12-09 01:00:00] run_dir=D:\\DL\\train_out\\{sub}{rid}"]
    lines += [f"[2026-12-09 01:30:00] thời gian lần gọi này={c}s; {{'max_allocated_gib': 1.0}}" for c in calls]
    (d / "log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_training_budget_reads_final_json_and_log_time(tmp_path):
    train_out, main_runs = tmp_path / "train_out", tmp_path / "runs"
    write_train_log(main_runs, "b2_lr3e-3_s0", [2061.0])
    write_train_log(main_runs, "b2_lr3e-3_s0", [999.0], e20=False, ts="20261205_000000")     # run 16 epoch, phải bị bỏ qua
    put_final(train_out / "e20", "b2", 3e-3, 0, 0.48)
    b = S.training_budget(train_out / "e20", main_runs, ["b2_lr3e-3_s0"])
    r = b["b2_lr3e-3_s0"]
    assert r["steps"] == 11980 and r["epochs"] == 20 and r["batch_size"] == 2 and r["gpu"] == "GPU giả"
    assert r["call_secs"] == [2061.0] and r["total_sec"] == 2061.0
    assert r["log"].endswith("train_b2_lr3e-3_s0_20261209_010000/log.txt")


def test_training_budget_sums_resumed_calls_and_flags_missing_log(tmp_path):
    train_out, main_runs = tmp_path / "train_out", tmp_path / "runs"
    main_runs.mkdir()
    write_train_log(main_runs, "b3_lr1e-3_s0", [100.0, 50.5])
    put_final(train_out / "e20", "b3", 1e-3, 0, 0.37)
    put_final(train_out / "e20", "b3", 1e-3, 1, 0.37)
    b = S.training_budget(train_out / "e20", main_runs, ["b3_lr1e-3_s0", "b3_lr1e-3_s1"])
    assert b["b3_lr1e-3_s0"]["total_sec"] == 150.5 and len(b["b3_lr1e-3_s0"]["call_secs"]) == 2
    assert b["b3_lr1e-3_s1"]["total_sec"] is None and b["b3_lr1e-3_s1"]["log"] is None


def test_cli_writes_json_and_md_without_banned_words_and_refuses_overwrite(tmp_path, runs):
    train_out, main_runs = tmp_path / "train_out", tmp_path / "main_runs"
    main_runs.mkdir()
    e20 = write_grid(tmp_path, "e20.yaml", [1e-3, 3e-3], out_subdir="e20")
    e16 = write_grid(tmp_path, "e16.yaml", [1e-3, 1e-4])
    for m, lrs in (("b2", (1e-3, 3e-3)), ("b3", (1e-3, 3e-3))):
        for lr in lrs:
            for s in range(3):
                put_final(train_out / "e20", m, lr, s, 0.4 + 0.01 * s + (0.05 if lr == 3e-3 and m == "b2" else 0))
    for m in ("b2", "b3"):
        for lr in (1e-3, 1e-4):
            for s in range(3):
                put_final(train_out, m, lr, s, 0.3)
    for rid in B2_IDS + B3_IDS:
        write_train_log(main_runs, rid, [100.0])
    b0v = put_b0(main_runs, "eval_b0_acdc_valid_X", "acdc_valid", 0.25)
    b0c = put_b0(main_runs, "eval_b0_cityscapes_X", "cityscapes_val", 0.74, cond=False)
    out_json, out_md = tmp_path / "o.json", tmp_path / "o.md"
    args = ["--runs-dir", str(runs), "--train-out", str(train_out), "--main-runs", str(main_runs),
            "--b0-valid", str(b0v.parent), "--b0-cityscapes", str(b0c.parent),
            "--grid-e20", str(e20), "--grid-e16", str(e16), "--out-json", str(out_json), "--out-md", str(out_md)]
    S.main(args)
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["ids"]["b2"] == B2_IDS and data["ids"]["b3"] == B3_IDS and data["ids"]["b1"] == ["b1_adabn_exact"]
    assert set(data["datasets"]) == {"valid", "test406", "testclean267", "cityscapes"}
    md = out_md.read_text(encoding="utf-8")
    assert not any(w in md.lower() for w in BANNED)
    assert "b2_lr3e-3_s0" in md and "final.json" in md
    assert data["ids"]["b0"] == ["b0_original"]
    assert data["datasets"]["valid"]["runs"]["b0_original"]["miou"] == 0.25
    assert data["datasets"]["cityscapes"]["runs"]["b0_original"]["miou"] == 0.74
    assert data["datasets"]["test406"]["runs"]["b0_original"] is None and data["datasets"]["test406"]["missing"] == []
    assert md.count("A không chạy B0 trên test") == 2                       # test406 và testclean267
    with pytest.raises(FileExistsError):
        S.main(args)


@pytest.mark.parametrize("ds_name", ["valid", "cityscapes"])
def test_markdown_table_rows_have_same_column_count(runs, ds_name):
    for p in runs.glob("%s_b3_lr1e-3_s2_*" % ds_name):          # thêm một run thiếu để kiểm dòng "CHƯA CÓ"
        (p / "metrics.json").unlink()
        p.rmdir()
    ds = S.dataset_summary(runs, ds_name, {"b1": ["b1_adabn_exact"], "b2": B2_IDS, "b3": B3_IDS})
    tables, cur = [], []
    for line in S.render_dataset(ds, ds_name).splitlines():
        if line.startswith("|"):
            cur.append(line)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    assert len(tables) == 2
    for t in tables:
        counts = {len(l.strip().strip("|").split("|")) for l in t}
        assert len(counts) == 1, (counts, t[:3])


# ---------------------------------------------------------------- B0 (scripts/eval_model.py)
def eval_model_metrics(ds, miou, cond=True):
    """metrics.json kiểu eval_model.py: có thêm miou_plus1, input_shapes, ...; không có model_ckpt/allow_test."""
    m = fake_metrics(miou, cond=cond)
    for k in ("allow_test", "total_sec"):
        m.pop(k, None)
    m.update({"dataset": ds, "miou_plus1": miou + 0.5, "iou_plus1": {c: 0.9 for c in CLASSES}, "bn_stats": None,
              "bn_stats_sha256": None, "model": {"finetuned_params": None}, "eval_size": "native", "total_sec": 9.0})
    return m


def put_b0(root, name, ds, miou, cond=True, **patch):
    d = Path(root) / name
    d.mkdir(parents=True)
    m = eval_model_metrics(ds, miou, cond)
    m.update(patch)
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    return d / "metrics.json"


def test_read_b0_uses_standard_miou_not_plus1(tmp_path):
    p = put_b0(tmp_path, "b0v", "acdc_valid", 0.25)
    r = S.read_b0(p, "acdc_valid")
    assert r["miou"] == 0.25 and r["pixel_acc"] == 0.25 + 0.1 and r["n_images"] == 10
    assert r["iou"]["car"] == 0.25 + 0.02 and r["per_condition"]["night"] == 0.25 + 0.02
    assert r["path"].endswith("b0v/metrics.json")


def test_read_b0_cityscapes_has_no_conditions(tmp_path):
    r = S.read_b0(put_b0(tmp_path, "b0c", "cityscapes_val", 0.74, cond=False), "cityscapes_val")
    assert r["miou"] == 0.74 and r["per_condition"] is None


def test_read_b0_rejects_wrong_dataset_or_adapted_model(tmp_path):
    with pytest.raises(ValueError):
        S.read_b0(put_b0(tmp_path, "a", "acdc_valid", 0.25), "cityscapes_val")
    with pytest.raises(ValueError):
        S.read_b0(put_b0(tmp_path, "b", "acdc_valid", 0.25, bn_stats="runs/x/bn_stats.pt"), "acdc_valid")
    with pytest.raises(ValueError):
        S.read_b0(put_b0(tmp_path, "c", "acdc_valid", 0.25, model={"finetuned_params": {"method": "b2"}}), "acdc_valid")


def test_dataset_summary_with_b0_row_and_markdown(runs, tmp_path):
    b0 = S.read_b0(put_b0(tmp_path, "b0v", "acdc_valid", 0.25), "acdc_valid")
    groups = {"b0": ["b0_original"], "b1": ["b1_adabn_exact"], "b2": B2_IDS, "b3": B3_IDS}
    ds = S.dataset_summary(runs, "valid", groups, fixed={"b0_original": b0})
    assert ds["runs"]["b0_original"]["miou"] == 0.25 and ds["missing"] == []
    md = S.render_dataset(ds, "valid")
    assert "b0_original" in md and "b0v/metrics.json" in md and "B0" in md
    assert "25.00" in md


def test_b0_not_run_on_test_shows_dash_note_and_is_not_missing(runs):
    groups = {"b0": ["b0_original"], "b1": ["b1_adabn_exact"], "b2": B2_IDS, "b3": B3_IDS}
    ds = S.dataset_summary(runs, "test406", groups, fixed={"b0_original": None}, notes={"b0_original": "A không chạy B0 trên test"})
    assert ds["missing"] == [] and ds["runs"]["b0_original"] is None
    md = S.render_dataset(ds, "test406")
    row = next(l for l in md.splitlines() if l.startswith("| b0_original"))
    assert "A không chạy B0 trên test" in row and "—" in row
    iou_rows = [l for l in md.splitlines() if l.startswith("| road") or l.startswith("| car")]
    assert len(iou_rows) == 2                                             # bảng IoU vẫn có lớp dù B0 đứng đầu và trống


def test_b0_missing_file_on_valid_is_reported(runs):
    groups = {"b0": ["b0_original"], "b1": ["b1_adabn_exact"], "b2": B2_IDS, "b3": B3_IDS}
    ds = S.dataset_summary(runs, "valid", groups, fixed={"b0_original": None})
    assert ds["missing"] == ["b0_original"]
