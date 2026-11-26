from collections import defaultdict
from pathlib import Path

from src.data.acdc_listing import CONDITIONS, gt_path_for, parse_rgb, read_listing, run_id

ROOT = Path(__file__).resolve().parents[1]
RGB = read_listing(ROOT / "data_lists" / "rgb_anon_trainvaltest.txt")
GT = set(read_listing(ROOT / "data_lists" / "gt_trainval.txt"))
TRAIN = read_listing(ROOT / "splits" / "acdc_train.txt")
VALID = read_listing(ROOT / "splits" / "acdc_valid.txt")


def _seqs(paths):
    d = defaultdict(set)
    for p in paths:
        r = parse_rgb(p)
        d[r["cond"]].add(run_id(r["seq"]))
    return d


def test_splits_disjoint_by_run_id():
    st, sv = _seqs(TRAIN), _seqs(VALID)
    for c in CONDITIONS:
        assert st[c] and sv[c], c
        assert not (st[c] & sv[c]), c
    assert not (set(TRAIN) & set(VALID))


def test_splits_cover_acdc_train():
    all_train = {r["path"] for p in RGB if (r := parse_rgb(p)) and r["split"] == "train"}
    assert len(all_train) == 1600
    assert set(TRAIN) | set(VALID) == all_train
    assert len(TRAIN) + len(VALID) == 1600


def test_splits_only_train_split():
    assert all(parse_rgb(p)["split"] == "train" for p in TRAIN + VALID)


def test_every_image_has_label():
    for p in TRAIN + VALID:
        assert gt_path_for(p) in GT, p


def test_valid_fraction_per_condition():
    """20 ± 10% mỗi điều kiện; rain được miễn cận trên (chỉ 3 lần quay), vẫn ≥ 10%."""
    for c in CONDITIONS:
        n_v = sum(1 for p in VALID if parse_rgb(p)["cond"] == c)
        r = n_v / 400
        assert r >= 0.10, c
        if c != "rain":
            assert r <= 0.30, c


def test_run_id():
    assert run_id("GOPR0475") == "0475"
    assert run_id("GP020475") == "0475"


CLEAN = read_listing(ROOT / "splits" / "acdc_test_clean.txt")


def test_test_clean():
    val = {r["path"] for p in RGB if (r := parse_rgb(p)) and r["split"] == "val"}
    assert CLEAN and set(CLEAN) <= val
    tr = _seqs(TRAIN)
    for p in CLEAN:
        r = parse_rgb(p)
        assert run_id(r["seq"]) not in tr[r["cond"]], p


def test_rain_valid_is_0402():
    assert _seqs(VALID)["rain"] == {"0402"}
