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


# ---------------------------------------------------------------- Cityscapes từ thư mục đã giải nén
import os  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

CS_CITIES = ("alpha", "beta")


def _fake_cs(tmp_path, real_png=False):
    """Cây thư mục giả: val/train/test, ảnh + 4 loại nhãn + polygons, mỗi thành phố 2 ảnh."""
    root = tmp_path / "cs"
    for split in ("train", "val", "test"):
        for city in CS_CITIES:
            for k in range(2):
                stem = f"{city}_000000_{k:06d}"
                img = root / "leftImg8bit" / split / city / f"{stem}_leftImg8bit.png"
                img.parent.mkdir(parents=True, exist_ok=True)
                gdir = root / "gtFine" / split / city
                gdir.mkdir(parents=True, exist_ok=True)
                if real_png:
                    cv2.imwrite(str(img), np.full((8, 16, 3), 10 + k, np.uint8))
                    cv2.imwrite(str(gdir / f"{stem}_gtFine_labelIds.png"), np.full((8, 16), 7, np.uint8))
                else:
                    img.write_bytes(b"img-" + str(img.name).encode() + split.encode())
                    (gdir / f"{stem}_gtFine_labelIds.png").write_bytes(b"lab-" + stem.encode() + split.encode())
                for kind in ("color.png", "instanceIds.png", "polygons.json", "trainIds.png"):
                    (gdir / f"{stem}_gtFine_{kind}").write_bytes(b"other")
    return root


def test_cs_dir_only_val_and_two_patterns(tmp_path):
    root = _fake_cs(tmp_path)
    names = [n for n, _ in ps.cityscapes_dir_sources(root)]
    assert len(names) == 2 * 2 * len(CS_CITIES) and names == sorted(names)
    assert all(n.startswith(("leftImg8bit/val/", "gtFine/val/")) for n in names)
    assert all(n.endswith(("_leftImg8bit.png", "_gtFine_labelIds.png")) for n in names)
    assert not any("train" in n.split("/") or "test" in n.split("/") for n in names)
    assert sum(n.endswith("_leftImg8bit.png") for n in names) == sum(n.endswith("_gtFine_labelIds.png") for n in names) == 4


def test_cs_dir_zip_entry_names_and_unzip_layout(tmp_path):
    root = _fake_cs(tmp_path)
    out = tmp_path / "o"
    rows = ps.pack_cityscapes_dir(root, out)
    assert rows[0][0] == "cityscapes_val.zip" and rows[0][1] == 8
    with zipfile.ZipFile(out / "cityscapes_val.zip") as z:
        infos = z.infolist()
        assert all("\\" not in i.filename and not i.is_dir() for i in infos)
        assert all(i.compress_type == zipfile.ZIP_STORED and i.date_time == (1980, 1, 1, 0, 0, 0) for i in infos)
        assert all((i.external_attr >> 16) == 0o100644 and i.create_system == 3 for i in infos)
        z.extractall(tmp_path / "x")
    for n, p in ps.cityscapes_dir_sources(root):
        assert (tmp_path / "x" / n).read_bytes() == p.read_bytes()   # unzip ra đúng <root>/leftImg8bit/val/... và gtFine/val/...
    assert not (tmp_path / "x" / "leftImg8bit" / "train").exists()
    assert not list((tmp_path / "o").glob("*.tmp"))


def test_cs_dir_refuses_overwrite_and_dry_run_creates_nothing(tmp_path):
    root = _fake_cs(tmp_path)
    out = tmp_path / "o"
    rows = ps.pack_cityscapes_dir(root, out, dry_run=True)
    assert rows[0][1] == 8 and rows[0][2] == sum(p.stat().st_size for _, p in ps.cityscapes_dir_sources(root))
    assert not out.exists()
    ps.pack_cityscapes_dir(root, out)
    before = (out / "cityscapes_val.zip").read_bytes()
    with pytest.raises(SystemExit, match="từ chối ghi đè"):
        ps.pack_cityscapes_dir(root, out)
    assert (out / "cityscapes_val.zip").read_bytes() == before


def test_cs_dir_zip_is_byte_identical_when_source_mtime_changes(tmp_path):
    root = _fake_cs(tmp_path)
    ps.pack_cityscapes_dir(root, tmp_path / "o1")
    for _, p in ps.cityscapes_dir_sources(root):
        os.utime(p, (1_000_000_000, 1_000_000_000))   # đổi mtime nguồn giữa hai lần gói
    ps.pack_cityscapes_dir(root, tmp_path / "o2")
    a = (tmp_path / "o1" / "cityscapes_val.zip").read_bytes()
    b = (tmp_path / "o2" / "cityscapes_val.zip").read_bytes()
    assert a == b and ps.sha256_of(tmp_path / "o1" / "cityscapes_val.zip") == ps.sha256_of(tmp_path / "o2" / "cityscapes_val.zip")


def test_cs_dir_missing_val_stops(tmp_path):
    with pytest.raises(SystemExit, match="không có thư mục"):
        ps.cityscapes_dir_sources(tmp_path / "khong_co")


def test_cs_verify_ok_counts_pairs_and_reports_hash(tmp_path):
    from src.engine.config import load_config
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "base.yaml")["data"]
    root = _fake_cs(tmp_path, real_png=True)
    ps.pack_cityscapes_dir(root, tmp_path / "o")
    z = tmp_path / "o" / "cityscapes_val.zip"
    logs = []
    res = ps.verify_cityscapes_zip(z, root, cfg, log=logs.append)
    assert res["ok"] and res["n_entries"] == res["n_source"] == 8 and res["pairs_found"] == res["n_images"] == res["n_labels"] == 4
    assert res["sha_match"] == 8 and res["sha_mismatch"] == 0 and res["n_backslash"] == 0 and res["n_not_whitelisted"] == 0
    assert res["zip_sha256"] == ps.sha256_of(z) and res["zip_bytes"] == z.stat().st_size
    assert res["read_samples"] and res["read_samples"][0]["x_shape"] == [3, 8, 16]
    assert any(res["zip_sha256"] in l for l in logs) and any("ĐẠT" in l for l in logs)


def test_cs_verify_detects_changed_source_and_missing_entry(tmp_path):
    root = _fake_cs(tmp_path)
    ps.pack_cityscapes_dir(root, tmp_path / "o")
    z = tmp_path / "o" / "cityscapes_val.zip"
    name, path = ps.cityscapes_dir_sources(root)[0]
    path.write_bytes(b"da-bi-sua")                       # nguồn đổi sau khi gói
    res = ps.verify_cityscapes_zip(z, root, None, log=None)
    assert res["sha_mismatch"] == 1 and not res["ok"]
    path.unlink()                                        # nguồn mất: zip có entry thừa so với nguồn
    res = ps.verify_cityscapes_zip(z, root, None, log=None)
    assert res["extra"] == [name] and not res["ok"]


def test_cs_cli_no_longer_reads_colab_paths_and_keeps_zip_function():
    src = (Path(ps.__file__)).read_text(encoding="utf-8")
    body = src[src.index("def main()"):]
    assert 'load_paths("colab")' not in body and "pack_cityscapes_dir(" in body and "--verify" in body
    assert "def pack_cityscapes(gt_zip, rgb_zip" in src and "CLI (--dataset cityscapes) không còn gọi hàm này" in src
