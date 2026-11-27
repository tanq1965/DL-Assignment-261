import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.data.acdc_dataset import ACDCDataset, TestSetAccessError, check_test_guard
from src.data.acdc_listing import CONDITIONS, gt_path_for, parse_rgb
from src.engine.config import load_config
from src.engine.measure import net_input_size

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "base.yaml")
EC = load_config(ROOT / "configs" / "eval_b0_acdc_valid.yaml")
sys.path.insert(0, str(ROOT / "scripts"))


def _lines(name):
    return [l.strip() for l in (ROOT / "splits" / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def test_config_and_listing_counts():
    v, t = _lines("acdc_valid.txt"), _lines("acdc_train.txt")
    assert EC["dataset"] == "acdc_valid" and EC["list"] == "splits/acdc_valid.txt" and EC["batch_size"] == 1
    assert len(v) == len(set(v)) == EC["expected_n_images"] == 402
    cnt = {c: 0 for c in CONDITIONS}
    for p in v:
        cnt[parse_rgb(p)["cond"]] += 1
    assert cnt == EC["expected_per_condition"] == {"fog": 81, "night": 93, "rain": 154, "snow": 74}
    assert not set(v) & set(t)


def test_dataset_order_matches_listing_and_guard_not_blocking():
    ds = ACDCDataset(ROOT / "nonexistent_root", ROOT / "splits" / "acdc_valid.txt", CFG["data"], "eval")
    assert ds.rgb_paths == _lines("acdc_valid.txt")  # cùng thứ tự dòng
    assert [parse_rgb(p)["cond"] for p in ds.rgb_paths] == [parse_rgb(p)["cond"] for p in _lines("acdc_valid.txt")]


def test_guard_still_blocks_test_and_val():
    with pytest.raises(TestSetAccessError):
        ACDCDataset(ROOT / "x", ROOT / "splits" / "acdc_test_clean.txt", CFG["data"], "eval")
    with pytest.raises(TestSetAccessError):
        check_test_guard("r", "x.txt", ["rgb_anon/fog/val/S/a_rgb_anon.png"])


def test_native_input_size():
    assert net_input_size(None, [1080, 1920]) == [1088, 1920]


class _FakeLog:
    def __init__(self):
        self.lines, self.metrics = [], None

    def log(self, m):
        self.lines.append(m)

    def save_metrics(self, m):
        self.metrics = m


def _fake_net(x):  # luôn dự đoán lớp 0
    n, _, h, w = x.shape
    lg = torch.zeros(n, 19, h, w)
    lg[:, 0] = 1.0
    return (lg,)


def _make_tree(tmp_path, fills):
    """Mỗi điều kiện 1 ảnh 64x96; nhãn toàn một giá trị (fills[cond])."""
    paths = []
    for cond in CONDITIONS:
        rel = f"rgb_anon/{cond}/train/GOPR0001/GOPR0001_frame_000001_rgb_anon.png"
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        g = tmp_path / gt_path_for(rel)
        g.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp_path / rel), np.full((64, 96, 3), 90, np.uint8))
        cv2.imwrite(str(g), np.full((64, 96), fills[cond], np.uint8))
        paths.append(rel)
    lst = tmp_path / "list.txt"
    lst.write_text("\n".join(paths) + "\n", encoding="utf-8")
    return lst


def _run(tmp_path, ec_over):
    import eval_model as em
    fills = {"fog": 0, "night": 1, "rain": 0, "snow": 255}  # snow toàn ignore
    lst = _make_tree(tmp_path, fills)
    ec = {**EC, "list": str(lst), "expected_n_images": 4,
          "expected_per_condition": {c: 1 for c in CONDITIONS}, **ec_over}
    lg = _FakeLog()
    import types
    a = types.SimpleNamespace(dataset="acdc_valid")
    p = {"acdc_trainval_root": str(tmp_path), "pretrained_ckpt": "x.pth"}
    # list nằm ngoài ROOT: ROOT / abs path = abs path (pathlib)
    em.run_acdc(a, ec, CFG, p, lg, _fake_net, None, "cpu", "deadbeef", 256)
    return lg


def test_run_acdc_per_condition_accumulation(tmp_path):
    lg = _run(tmp_path, {})
    m = lg.metrics
    assert m["n_images"] == 4 and m["n_per_condition"] == {c: 1 for c in CONDITIONS}
    assert m["checkpoint_sha256"] == "deadbeef" and m["verdict"] is None and [tuple(s) for s in m["input_shapes"]] == [(64, 96)]
    cmt = torch.tensor(m["confusion_matrix"])
    assert torch.equal(cmt, sum(torch.tensor(m["per_condition"][c]["confusion_matrix"]) for c in CONDITIONS))
    px = 64 * 96
    assert cmt[0, 0] == 2 * px and cmt[1, 0] == px and cmt.sum() == 3 * px  # snow (255) không vào ma trận
    pc = m["per_condition"]
    assert pc["fog"]["pixel_acc"] == 1.0 and pc["night"]["pixel_acc"] == 0.0 and pc["rain"]["pixel_acc"] == 1.0
    assert pc["snow"]["n_classes_in_mean"] == 0 and pc["snow"]["miou"] != pc["snow"]["miou"]  # nan
    assert pc["fog"]["n_classes_in_mean"] == 1 and pc["night"]["n_classes_in_mean"] == 2
    assert m["pixel_acc"] == pytest.approx(2 / 3) and m["n_classes_in_mean"] == 2


def test_run_acdc_stops_on_count_mismatch(tmp_path):
    with pytest.raises(SystemExit) as e:
        _run(tmp_path, {"expected_per_condition": {"fog": 2, "night": 1, "rain": 1, "snow": 1}})
    assert e.value.code == 3
    with pytest.raises(SystemExit) as e:
        _run(tmp_path / "b", {"expected_n_images": 5})
    assert e.value.code == 3
