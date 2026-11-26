import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pack_subsets as ps  # noqa: E402

CONDS = ("fog", "night", "rain", "snow")


def _fake_acdc(tmp_path):
    rgb, gt = tmp_path / "rgb.zip", tmp_path / "gt.zip"
    with zipfile.ZipFile(rgb, "w") as zr, zipfile.ZipFile(gt, "w") as zg:
        zr.writestr("License.pdf", b"x")
        zr.writestr("rgb_anon/", b"")
        for c in CONDS:
            for sp in ("train", "val", "test"):
                for sfx in ("", "_ref"):
                    for k in range(4):
                        stem = f"GOPR{k:04d}_frame_{k:06d}"
                        name = f"rgb_anon/{c}/{sp}{sfx}/GOPR{k:04d}/{stem}_rgb{'_ref' if sfx else ''}_anon.png"
                        zr.writestr(name, b"img-" + name.encode())
                        if sp != "test" and not sfx:
                            for kind in ("labelTrainIds", "labelIds", "labelColor", "invIds"):
                                zg.writestr(f"gt/{c}/{sp}/GOPR{k:04d}/{stem}_gt_{kind}.png", b"lab")
    return gt, rgb


def test_acdc_whitelist(tmp_path):
    gt, rgb = _fake_acdc(tmp_path)
    out = tmp_path / "out"
    rows = {r[0]: r for r in ps.pack_acdc(gt, rgb, out, 3, 42)}
    with zipfile.ZipFile(out / "acdc_trainval_dev.zip") as z:
        names = z.namelist()
    assert len(names) == 4 * 4 * 2  # 4 điều kiện x 4 ảnh x (ảnh + labelTrainIds)
    assert all("/train/" in n for n in names)
    assert not any("test" in n or "_ref" in n for n in names)
    assert all(n.endswith(("_rgb_anon.png", "_gt_labelTrainIds.png")) for n in names)
    with zipfile.ZipFile(out / "acdc_val_TEST.zip") as z:
        assert all("/val/" in n for n in z.namelist())
    with zipfile.ZipFile(out / "data_sample.zip") as z:
        names = z.namelist()
    assert len(names) == 3 * 4 * 2
    assert all("/train/" in n for n in names)
    assert rows["data_sample.zip"][1] == 24


def test_sample_deterministic(tmp_path):
    names = [f"rgb_anon/{c}/train/S/f{k}_rgb_anon.png" for c in CONDS for k in range(10)]
    assert ps.pick_sample(names, 3, 1) == ps.pick_sample(names, 3, 1)


def test_cityscapes_whitelist(tmp_path):
    rgb, gt = tmp_path / "r.zip", tmp_path / "g.zip"
    with zipfile.ZipFile(rgb, "w") as zr, zipfile.ZipFile(gt, "w") as zg:
        for sp in ("train", "val", "test"):
            zr.writestr(f"leftImg8bit/{sp}/aachen/aachen_000000_000019_leftImg8bit.png", b"i")
            for k in ("labelIds", "instanceIds", "color", "polygons"):
                ext = "json" if k == "polygons" else "png"
                zg.writestr(f"gtFine/{sp}/aachen/aachen_000000_000019_gtFine_{k}.{ext}", b"g")
    rows = ps.pack_cityscapes(gt, rgb, tmp_path / "o")
    with zipfile.ZipFile(tmp_path / "o" / "cityscapes_val.zip") as z:
        assert sorted(z.namelist()) == [
            "gtFine/val/aachen/aachen_000000_000019_gtFine_labelIds.png",
            "leftImg8bit/val/aachen/aachen_000000_000019_leftImg8bit.png"]
    assert rows[0][1] == 2


def test_free_space_stop(tmp_path):
    with pytest.raises(SystemExit):
        ps.check_free_space(tmp_path, 10**18)


def test_missing_local_paths_message(tmp_path):
    from src.engine.config import load_paths
    (tmp_path / "configs").mkdir()
    with pytest.raises(FileNotFoundError, match="paths_local.example.yaml"):
        load_paths("local", root=tmp_path)
