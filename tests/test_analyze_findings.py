import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_confusion as ac  # noqa: E402
import analyze_findings as F  # noqa: E402

N = 19
FORBIDDEN = ["do ", "vì ", "nguyên nhân", "sẽ "]  # danh sách từ cấm trong phần quan sát (không phân biệt hoa thường)


def rand_mat(seed, scale=50):
    rng = np.random.default_rng(seed)
    m = rng.integers(0, scale, size=(N, N)).astype(np.int64)
    m[np.diag_indices(N)] += rng.integers(100, 2000, size=N)
    return m


def metrics_block(mat, n_images=10):
    r = ac.analyze({"x": mat})["x"]
    tp = np.diag(mat).sum()
    return {"n_images": n_images, "miou": r["miou_all"], "iou": dict(zip(F.CLASS_NAMES, r["iou"])),
            "pixel_acc": float(tp / mat.sum()), "n_classes_in_mean": r["n_classes_in_mean"], "confusion_matrix": mat.tolist()}


def write_run(base, name, mats, with_cond=True, gpu_line=True):
    """mats: {"total": m, "fog": m, ...}; with_cond=False: kiểu Cityscapes (không có per_condition)."""
    d = base / name
    d.mkdir(parents=True)
    m = metrics_block(mats["total"])
    m["dataset"] = "acdc_valid" if with_cond else "cityscapes_val"
    if with_cond:
        m["per_condition"] = {c: metrics_block(mats[c]) for c in F.CONDS}
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    if gpu_line:
        (d / "log.txt").write_text("[2026-11-28 10:00:00] run=x\n[2026-11-28 10:00:01] torch 2.11.0+cu130; luồng\n"
                                   "[2026-11-28 10:00:01] GPU: FakeGPU; VRAM 4.00 GiB\n", encoding="utf-8")
    return d


def make_world(base, seed=0, conds=None):
    conds = conds or {c: rand_mat(seed + i + 1) for i, c in enumerate(F.CONDS)}
    total = sum(conds.values())
    b0 = {"total": total, **conds}
    paths = {}
    paths["b0_acdc"] = str(write_run(base, "b0_acdc", b0))
    paths["b0_cityscapes"] = str(write_run(base, "b0_cs", {"total": rand_mat(seed + 50, 10)}, with_cond=False))
    paths["b0_cityscapes_alt"] = str(write_run(base, "b0_cs_alt", {"total": rand_mat(seed + 50, 10)}, with_cond=False))
    for i, role in enumerate(["b1_momentum", "b1_pooled1", "b1_exact"]):
        cm = {c: rand_mat(seed + 100 + 10 * i + j) for j, c in enumerate(F.CONDS)}
        paths[role] = str(write_run(base, role, {"total": sum(cm.values()), **cm}))
    return paths


# ---- IoU/mIoU tính lại từ confusion matrix (tính tay)
def test_iou_from_matrix_by_hand():
    m = np.zeros((N, N), dtype=np.int64)
    m[0, 0], m[0, 1], m[1, 1], m[1, 0] = 8, 2, 4, 1
    iou = F.iou_list(m)
    assert iou[0] == pytest.approx(8 / 11) and iou[1] == pytest.approx(4 / 7)
    assert all(math.isnan(v) for v in iou[2:])  # lớp vắng: TP+FP+FN = 0
    r = ac.analyze({"x": m})["x"]
    assert r["miou_all"] == pytest.approx((8 / 11 + 4 / 7) / 2) and r["n_classes_in_mean"] == 2  # lớp vắng không vào trung bình


def test_check_block_ok_and_detects_mismatch():
    m = rand_mat(1)
    blk = metrics_block(m)
    n, worst = F.check_block(blk, m, "t")
    assert n == N + 1 and worst < 1e-12
    bad = json.loads(json.dumps(blk))
    bad["iou"]["road"] += 1e-6
    with pytest.raises(F.ConsistencyError, match="IoU road"):
        F.check_block(bad, m, "t")
    bad = json.loads(json.dumps(blk))
    bad["miou"] += 1e-6
    with pytest.raises(F.ConsistencyError, match="miou"):
        F.check_block(bad, m, "t")
    ok = json.loads(json.dumps(blk))
    ok["iou"]["road"] += 1e-11  # dưới ngưỡng 1e-9
    F.check_block(ok, m, "t")


def test_check_block_nan_must_agree():
    m = np.zeros((N, N), dtype=np.int64)
    m[0, 0] = 5
    blk = metrics_block(m)
    assert math.isnan(blk["iou"]["sidewalk"])
    F.check_block(blk, m, "t")  # nan khớp nan
    blk["iou"]["sidewalk"] = 0.0
    with pytest.raises(F.ConsistencyError):
        F.check_block(blk, m, "t")


def test_check_block_n_classes_mismatch():
    m = rand_mat(2)
    blk = metrics_block(m)
    blk["n_classes_in_mean"] = 18
    with pytest.raises(F.ConsistencyError, match="n_classes_in_mean"):
        F.check_block(blk, m, "t")


# ---- cờ † ở biên 0,1%
def test_low_support_boundary():
    assert F.low_support(999, 1_000_000) is True       # 0,0999% < 0,1%
    assert F.low_support(1000, 1_000_000) is False     # đúng 0,1%: không đánh †
    assert F.low_support(1001, 1_000_000) is False
    assert F.low_support(0, 1_000_000) is True
    assert F.low_support(0, 0) is False


# ---- top-pair
def test_top_pairs_skips_diagonal_orders_and_ratio():
    m = np.zeros((N, N), dtype=np.int64)
    m[np.diag_indices(N)] = 10_000                      # đường chéo lớn nhưng phải bị bỏ
    m[3, 5] = 300
    m[1, 2] = 300                                       # hoà với (3,5): (1,2) đứng trước
    m[7, 0] = 500
    m[2, 2 + 1] = 40
    tp = F.top_pairs(m, 10)
    assert [(i, j) for i, j, _, _ in tp] == [(7, 0), (1, 2), (3, 5), (2, 3)]
    assert all(i != j for i, j, _, _ in tp)
    row7 = m[7].sum()
    assert tp[0][2] == 500 and tp[0][3] == pytest.approx(100.0 * 500 / row7)
    assert len(F.top_pairs(m, 2)) == 2


def test_most_predicted_as_and_weak_and_lowest():
    m = np.zeros((N, N), dtype=np.int64)
    m[4, 4], m[4, 9], m[4, 2] = 1, 30, 30             # hoà: chọn chỉ số nhỏ hơn (2)
    assert F.most_predicted_as(m, 4)[0] == 2 and F.most_predicted_as(m, 5) is None
    iou = [0.5, 0.04, float("nan"), 0.05, 0.01]
    assert F.weak_classes(iou) == [1, 4]               # đúng 5% không tính (chặt)
    assert F.lowest_iou_class(iou) == 4 and F.lowest_iou_class([float("nan")]) is None


# ---- mức giảm và sắp xếp, lớp vắng "–"
def test_drop_rows_sorting_and_absent():
    cs = [0.9, 0.8, float("nan"), 0.5] + [0.5] * (N - 4)
    acv = [0.1, 0.3, 0.2, float("nan")] + [0.5] * (N - 4)
    rows = F.drop_rows(cs, acv)
    assert [r[0] for r in rows[:2]] == [0, 1]                       # 0,8 giảm trước 0,5
    assert rows[0][3] == pytest.approx(0.8) and rows[1][3] == pytest.approx(0.5)
    assert [r[0] for r in rows[-2:]] == [2, 3] and rows[-1][3] is None  # thiếu giá trị ở cuối, theo chỉ số lớp
    assert F.pct(float("nan")) == "–" and F.sgn(None) == "–"
    ties = F.drop_rows([0.6] * N, [0.1] * N)
    assert [r[0] for r in ties] == list(range(N))                    # hoà: chỉ số lớp tăng dần


# ---- đọc run: thiếu per_condition, sha256
def test_load_run_without_per_condition_and_sha(tmp_path):
    d = write_run(tmp_path, "cs", {"total": rand_mat(3)}, with_cond=False)
    r = F.load_run(d, "b0_cityscapes")
    assert list(r["mats"]) == ["total"]
    assert r["sha256"] == hashlib.sha256((d / "metrics.json").read_bytes()).hexdigest()
    b, v, w = F.check_run(r)
    assert b == 1 and v == N + 1 and w < 1e-12
    assert F.load_run(d / "metrics.json", "x")["sha256"] == r["sha256"]  # nhận cả đường dẫn file
    assert r["gpu"].startswith("GPU: FakeGPU") and r["date"] == "2026-11-28"


def test_check_run_with_conditions(tmp_path):
    paths = make_world(tmp_path)
    r = F.load_run(paths["b0_acdc"], "b0_acdc")
    b, v, w = F.check_run(r)
    assert b == 5 and v == 5 * (N + 1) and w < 1e-12


# ---- tài liệu
def test_generate_is_byte_deterministic_and_has_sections(tmp_path):
    paths = make_world(tmp_path)
    gi = {"head": "a" * 40, "dirty": ["x.py"]}
    t1, shas, summary = F.generate(paths, "docs/x.md", [], gi, "CMD")
    t2, _, _ = F.generate(paths, "docs/x.md", [], gi, "CMD")
    assert t1.encode("utf-8") == t2.encode("utf-8")
    for sec in ["## 0. Nguồn", "## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7. Quan sát", "## 8. Hạn chế"]:
        assert sec in t1
    assert "CMD" in t1 and "a" * 40 in t1 and "`x.py`" in t1 and "FakeGPU" in t1
    assert "cùng `confusion_matrix`" in t1 and "đã kiểm" in t1
    assert "2026-11-28" in t1 and len(shas) == 6


def test_night_note_reads_list_or_falls_back(tmp_path, monkeypatch):
    lst = tmp_path / "valid.txt"
    nl = chr(10)
    lst.write_text(nl.join(["rgb_anon/night/train/GOPR0351/a.png", "rgb_anon/night/train/GOPR0351/b.png",
                            "rgb_anon/fog/train/GP01/c.png"]) + nl, encoding="utf-8")
    monkeypatch.setattr(F, "ROOT", tmp_path)
    assert F.night_recordings({"list": "valid.txt"}) == ["GOPR0351"]
    assert "một recording (GOPR0351)" in F.night_note({"list": "valid.txt"})
    lst.write_text(nl.join(["rgb_anon/night/train/GOPR0351/a.png", "rgb_anon/night/train/GP020351/b.png"]) + nl, encoding="utf-8")
    assert "2 recording" in F.night_note({"list": "valid.txt"})
    assert F.night_recordings({"list": "khong_co.txt"}) is None and "Không đọc được" in F.night_note({})


def test_generate_sorts_section1_by_drop(tmp_path):
    paths = make_world(tmp_path)
    t, _, _ = F.generate(paths, "docs/x.md", [], {"head": "h", "dirty": []}, "CMD")
    sec1 = t.split("## 1.")[1].split("## 2.")[0]
    rows = [l for l in sec1.splitlines() if l.startswith("| ") and "Mức giảm" not in l]
    drops = []
    for l in rows:
        cell = l.strip("|").split("|")[-1].strip()
        if cell != "–":
            drops.append(float(cell))
    assert drops == sorted(drops, reverse=True) and len(drops) == N


def test_observations_have_no_forbidden_words(tmp_path):
    paths = make_world(tmp_path)
    runs = {role: F.load_run(p, role) for role, p in paths.items()}
    obs = F.observations(F.build_data(runs))
    assert len(obs) >= 10
    text = "\n".join(obs).lower()
    for w in FORBIDDEN:
        assert w not in text, w
    t, _, _ = F.generate(paths, "docs/x.md", [], {"head": "h", "dirty": []}, "CMD")
    sec7 = t.split("## 7. Quan sát")[1].split("## 8.")[0].lower()
    for w in FORBIDDEN:
        assert w not in sec7, w
    assert all("(mục " in o for o in obs)  # mỗi quan sát có mục tham chiếu


def test_expect_prefix_checked(tmp_path):
    paths = make_world(tmp_path)
    sha = F.load_run(paths["b0_acdc"], "b0_acdc")["sha256"]
    F.generate(paths, "docs/x.md", [f"b0_acdc={sha[:8]}"], {"head": "h", "dirty": []}, "CMD")
    with pytest.raises(SystemExit) as e:
        F.generate(paths, "docs/x.md", ["b0_acdc=00000000"], {"head": "h", "dirty": []}, "CMD")
    assert e.value.code == 2


def test_missing_role_stops(tmp_path):
    paths = make_world(tmp_path)
    paths.pop("b1_exact")
    with pytest.raises(SystemExit):
        F.generate(paths, "docs/x.md", [], {"head": "h", "dirty": []}, "CMD")


def test_cli_twice_gives_identical_bytes_and_prints_sha(tmp_path):
    paths = make_world(tmp_path)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    outs = []
    for k in (1, 2):
        out = tmp_path / f"out{k}.md"
        args = [sys.executable, "-X", "utf8", str(ROOT / "scripts" / "analyze_findings.py"), "--out", str(out)]
        for role, p in paths.items():
            args += ["--" + role.replace("_", "-"), p]
        r = subprocess.run(args, capture_output=True, text=True, env=env, encoding="utf-8", timeout=120)
        assert r.returncode == 0, r.stderr
        assert "sha256=" in r.stdout and "kiểm khớp" in r.stdout
        outs.append(out.read_bytes())
    assert outs[0].replace(b"out1.md", b"X") == outs[1].replace(b"out2.md", b"X")  # chỉ khác tên file đầu ra trong lệnh
    bad = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / "analyze_findings.py"), "--out", str(tmp_path / "o.md"),
                          *sum((["--" + r.replace("_", "-"), p] for r, p in paths.items()), []), "--expect", "b0_acdc=00000000"],
                         capture_output=True, text=True, env=env, encoding="utf-8", timeout=120)
    assert bad.returncode == 2


def test_script_does_not_run_models_or_read_images():
    src = (ROOT / "scripts" / "analyze_findings.py").read_text(encoding="utf-8")
    for bad in ("import torch", "cv2", "load_eval_model", "predict_labels", ".pth", "imread"):
        assert bad not in src, bad
    for rel in ("scripts/analyze_findings.py", "tests/test_analyze_findings.py"):
        assert "D" + "-0" not in (ROOT / rel).read_text(encoding="utf-8"), rel


# ---- run thật (chỉ khi có runs/)
REAL = {"b0_acdc": "eval_b0_acdc_valid_20261128_134751", "b0_cityscapes": "eval_b0_cityscapes_20261128_134931",
        "b1_momentum": "eval_b1_adabn_acdc_valid_20261128_134429", "b1_pooled1": "eval_b1s_adabn_pooled1_acdc_valid_20261128_134614",
        "b1_exact": "eval_b1x_adabn_exact_acdc_valid_20261128_202202"}


def test_real_runs_consistent_if_available():
    missing = [n for n in REAL.values() if not (ROOT / "runs" / n / "metrics.json").is_file()]
    if missing:
        pytest.skip(f"không có runs/{missing[0]}… (runs/ bị ignore, chỉ có trên máy A)")
    for role, name in REAL.items():
        r = F.load_run(ROOT / "runs" / name, role)
        b, v, w = F.check_run(r)
        assert w <= F.TOL and b >= 1


def weak_matrix(weak):
    """Ma trận 19x19: lớp 0 hỗ trợ rất lớn; lớp trong `weak` ({lớp: số điểm ảnh nhãn thật}) có IoU = 0 (toàn bộ bị dự đoán thành lớp 0)."""
    m = np.zeros((N, N), dtype=np.int64)
    for k in range(N):
        m[k, k] = 5000
    m[0, 0] = 2_000_000
    for k, n in weak.items():
        m[k, k] = 0
        m[k, 0] = n
    return m


def test_weak_class_observation_counts_daggers_per_condition(tmp_path):
    # tổng điểm ảnh có nhãn mỗi điều kiện ≈ 2.1e6 nên † khi < 0,1% tức khoảng < 2100 điểm ảnh
    spec = {"fog": {5: 100, 6: 100, 7: 50_000}, "night": {}, "rain": {8: 50_000}, "snow": {9: 100, 10: 100, 11: 100}}
    conds = {c: weak_matrix(w) for c, w in spec.items()}
    paths = make_world(tmp_path, conds=conds)
    runs = {role: F.load_run(p, role) for role, p in paths.items()}
    d = F.build_data(runs)
    for c, w in spec.items():
        assert len(F.weak_classes(d["ac_iou"][c])) == len(w)
        assert sum(F.low_support(d["ac_support"][c][k], d["ac_labeled"][c]) for k in w) == sum(1 for n in w.values() if n < 2000)
    obs = F.observations(d)
    line = next(o for o in obs if o.startswith("Số lớp có IoU < 5%"))
    assert ("fog 3 (trong đó 2 có †), night 0 (0 có †), rain 1 (0 có †), snow 3 (3 có †)") in line
    assert line.endswith("lớp † có dưới 0,1% điểm ảnh có nhãn của điều kiện (mục 3).") and "(mục 5)" in line
    assert not any(w in line.lower() for w in FORBIDDEN)
    t, _, _ = F.generate(paths, "docs/x.md", [], {"head": "h", "dirty": []}, "CMD")
    sec5 = t.split("## 5.")[1].split("IoU thấp nhất")[0]
    for c, w in spec.items():  # số † trong bảng mục 5 khớp số † trong câu quan sát
        rows = [l for l in sec5.splitlines() if l.startswith(f"| {c} |")]
        assert len([l for l in rows if "†" in l.split("|")[2]]) == sum(1 for n in w.values() if n < 2000)


def test_weak_observation_line_in_real_run_matches_table_if_available():
    missing = [n for n in REAL.values() if not (ROOT / "runs" / n / "metrics.json").is_file()]
    if missing:
        pytest.skip(f"không có runs/{missing[0]}… (runs/ bị ignore, chỉ có trên máy A)")
    runs = {role: F.load_run(ROOT / "runs" / name, role) for role, name in REAL.items()}
    line = next(o for o in F.observations(F.build_data(runs)) if o.startswith("Số lớp có IoU < 5%"))
    assert "fog 4 (trong đó 4 có †), night 10 (5 có †), rain 1 (0 có †), snow 2 (1 có †)" in line
