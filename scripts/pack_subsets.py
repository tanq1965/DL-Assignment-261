"""Đóng gói zip con từ zip gốc (copy từng member, không giải nén ra đĩa).

  --dataset acdc        (máy cục bộ, paths_local.yaml)
      acdc_trainval_dev.zip : ảnh + nhãn labelTrainIds của ACDC train
      acdc_val_TEST.zip     : ảnh + nhãn labelTrainIds của ACDC val (TẬP TEST, chỉ mở ở G4)
      data_sample.zip       : N ảnh/điều kiện, chỉ từ ACDC train, kèm nhãn
  --dataset cityscapes  (máy cục bộ, paths_local.yaml: cityscapes_root = THƯ MỤC đã giải nén, pack_output_dir)
      cityscapes_val.zip    : leftImg8bit/val + gtFine/val, chỉ *_leftImg8bit.png và *_gtFine_labelIds.png.
                              Entry dùng "/" và có tiền tố leftImg8bit/val/<city>/... và gtFine/val/<city>/...,
                              nên unzip vào <root> cho ra <root>/leftImg8bit/val/... và <root>/gtFine/val/....
                              Zip tái lập được từng byte (date_time và quyền file cố định, thứ tự entry cố định).
      --verify              : kiểm lại zip (số entry và tên, sha256 từng entry với file nguồn, entry có "\\"), giải nén vào
                              thư mục tạm ngoài repo, đọc bằng src/data/cityscapes_val.py; in sha256 và kích thước của zip.
                              Nếu zip đã có thì chỉ kiểm, không ghi lại.

Bộ lọc là whitelist theo cấu trúc trong data_lists/. Loại tuyệt đối: ACDC test, *_ref,
Cityscapes train/test.
"""
import argparse
import hashlib
import os
import random
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.acdc_listing import GT_RE, RGB_RE, gt_path_for  # noqa: E402
from src.engine.config import load_paths  # noqa: E402

CS_IMG_RE = re.compile(r"^leftImg8bit/val/[^/]+/[^/]+_leftImg8bit\.png$")
CS_GT_RE = re.compile(r"^gtFine/val/[^/]+/[^/]+_gtFine_labelIds\.png$")


def acdc_split_filter(split):
    def ok(name):
        for rx in (RGB_RE, GT_RE):
            m = rx.match(name)
            if m and m["split"] == split:
                return True
        return False
    return ok


def cityscapes_val_filter(name):
    return bool(CS_IMG_RE.match(name) or CS_GT_RE.match(name))


def select_members(zf, keep):
    """Danh sách ZipInfo thoả bộ lọc (bỏ thư mục)."""
    return [i for i in zf.infolist() if not i.is_dir() and keep(i.filename)]


def pick_sample(names, n_per_cond, seed):
    """Chọn n ảnh/điều kiện (ACDC train) theo seed. `names` là các đường dẫn ảnh rgb_anon."""
    by_cond = {}
    for n in sorted(names):
        m = RGB_RE.match(n)
        if m and m["split"] == "train":
            by_cond.setdefault(m["cond"], []).append(n)
    rng = random.Random(seed)
    out = []
    for c in sorted(by_cond):
        out += rng.sample(by_cond[c], min(n_per_cond, len(by_cond[c])))
    return sorted(out)


def check_free_space(out_dir, need_bytes, margin=1.05):
    free = shutil.disk_usage(out_dir).free
    if free < need_bytes * margin:
        raise SystemExit(f"DỪNG: không đủ dung lượng trống tại {out_dir}: "
                         f"cần ~{need_bytes*margin/1e9:.2f} GB, còn {free/1e9:.2f} GB.")


def write_subset(out_zip, sources, dry_run=False):
    """sources: list[(ZipFile, ZipInfo)]. Copy từng member sang zip mới (ZIP_STORED: PNG đã nén)."""
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    total = sum(i.file_size for _, i in sources)
    if dry_run:
        return len(sources), total
    check_free_space(out_zip.parent, total)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zo:
        for zf, info in sources:
            with zf.open(info) as src, zo.open(info.filename, "w", force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
    return len(sources), out_zip.stat().st_size


def pack_acdc(gt_zip, rgb_zip, out_dir, n_sample, seed, dry_run=False):
    rows = []
    with zipfile.ZipFile(gt_zip) as zg, zipfile.ZipFile(rgb_zip) as zr:
        for split, name in (("train", "acdc_trainval_dev.zip"), ("val", "acdc_val_TEST.zip")):
            keep = acdc_split_filter(split)
            src = [(zr, i) for i in select_members(zr, keep)] + \
                  [(zg, i) for i in select_members(zg, keep)]
            rows.append((name, *write_subset(Path(out_dir) / name, src, dry_run)))
        # data_sample: chỉ từ train
        rgb_train = select_members(zr, acdc_split_filter("train"))
        by_name = {i.filename: i for i in rgb_train}
        gt_by_name = {i.filename: i for i in select_members(zg, acdc_split_filter("train"))}
        src = []
        for n in pick_sample(list(by_name), n_sample, seed):
            src += [(zr, by_name[n]), (zg, gt_by_name[gt_path_for(n)])]
        rows.append(("data_sample.zip", *write_subset(Path(out_dir) / "data_sample.zip", src, dry_run)))
    return rows


def pack_cityscapes(gt_zip, rgb_zip, out_dir, dry_run=False):
    """Đóng gói từ HAI FILE ZIP GỐC của Cityscapes. CLI (--dataset cityscapes) không còn gọi hàm này: dữ liệu cục bộ là
    thư mục đã giải nén, xem pack_cityscapes_dir. Giữ lại cho trường hợp có hai zip gốc."""
    with zipfile.ZipFile(gt_zip) as zg, zipfile.ZipFile(rgb_zip) as zr:
        src = [(zr, i) for i in select_members(zr, cityscapes_val_filter)] + \
              [(zg, i) for i in select_members(zg, cityscapes_val_filter)]
        return [("cityscapes_val.zip", *write_subset(Path(out_dir) / "cityscapes_val.zip", src, dry_run))]


# ---------------------------------------------------------------- Cityscapes từ thư mục đã giải nén
CS_ZIP_NAME = "cityscapes_val.zip"
FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)   # ngày giờ cố định để zip tái lập được giữa các máy
FIXED_ATTR = (0o100644 << 16)              # file thường, quyền 644


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def cityscapes_dir_sources(root):
    """[(tên entry với "/", đường dẫn file nguồn)] chỉ val, chỉ *_leftImg8bit.png và *_gtFine_labelIds.png, sắp theo tên."""
    root = Path(root)
    out = []
    for kind in ("leftImg8bit", "gtFine"):
        base = root / kind / "val"
        if not base.is_dir():
            raise SystemExit(f"DỪNG: không có thư mục {base}")
        for p in base.rglob("*"):
            if p.is_file():
                name = p.relative_to(root).as_posix()
                if cityscapes_val_filter(name):
                    out.append((name, p))
    return sorted(out)


def write_dir_zip(out_zip, files, dry_run=False):
    """Ghi zip từ file trên đĩa: ZIP_STORED, ZipInfo với date_time/quyền/create_system cố định, ghi qua file tạm rồi đổi tên.
    Từ chối ghi đè. Trả về (số file, tổng byte nguồn nếu dry-run, kích thước zip nếu ghi)."""
    out_zip = Path(out_zip)
    total = sum(p.stat().st_size for _, p in files)
    if dry_run:
        return len(files), total
    if out_zip.exists():
        raise SystemExit(f"DỪNG: {out_zip} đã tồn tại; từ chối ghi đè (xoá tay nếu muốn gói lại, hoặc dùng --verify để chỉ kiểm)")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    check_free_space(out_zip.parent, total)
    tmp = out_zip.with_name(out_zip.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zo:
            for name, p in files:
                zi = zipfile.ZipInfo(name, date_time=FIXED_DATE_TIME)
                zi.compress_type = zipfile.ZIP_STORED
                zi.create_system = 3
                zi.external_attr = FIXED_ATTR
                zi.file_size = p.stat().st_size
                with open(p, "rb") as src, zo.open(zi, "w") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
        os.replace(tmp, out_zip)
    finally:
        if tmp.exists():
            tmp.unlink()
    return len(files), out_zip.stat().st_size


def pack_cityscapes_dir(root, out_dir, dry_run=False):
    files = cityscapes_dir_sources(root)
    return [(CS_ZIP_NAME, *write_dir_zip(Path(out_dir) / CS_ZIP_NAME, files, dry_run))]


def verify_cityscapes_zip(zip_path, root, data_cfg=None, read_samples=3, log=print):
    """Kiểm zip với thư mục nguồn. Trả về dict kết quả; mọi lệch đều được đếm (không im lặng).

    - so danh sách entry với danh sách nguồn (số lượng và tên), sha256 từng entry với file nguồn;
    - đếm entry chứa "\\" hoặc không khớp whitelist;
    - giải nén vào thư mục tạm NGOÀI repo, dùng src/data/cityscapes_val.py để đếm cặp ảnh-nhãn và đọc vài ảnh (nếu có data_cfg)."""
    zip_path = Path(zip_path)
    src = dict(cityscapes_dir_sources(root))
    res = {"zip": zip_path.name, "zip_bytes": zip_path.stat().st_size, "zip_sha256": sha256_of(zip_path)}
    with zipfile.ZipFile(zip_path) as z:
        infos = [i for i in z.infolist()]
        names = [i.filename for i in infos]
        res.update(n_entries=len(names), n_source=len(src), n_dirs=sum(i.is_dir() for i in infos),
                   n_backslash=sum("\\" in n for n in names), n_not_whitelisted=sum(not cityscapes_val_filter(n) for n in names),
                   missing=sorted(set(src) - set(names)), extra=sorted(set(names) - set(src)), duplicates=len(names) - len(set(names)),
                   n_images=sum(n.endswith("_leftImg8bit.png") for n in names), n_labels=sum(n.endswith("_gtFine_labelIds.png") for n in names))
        match = mismatch = 0
        for i in infos:
            if i.filename not in src:
                continue
            h = hashlib.sha256()
            with z.open(i) as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            if h.hexdigest() == sha256_of(src[i.filename]):
                match += 1
            else:
                mismatch += 1
        res.update(sha_match=match, sha_mismatch=mismatch)
        with tempfile.TemporaryDirectory(prefix="cs_verify_") as tmp:
            z.extractall(tmp)
            tmp = Path(tmp)
            imgs = sorted(p.relative_to(tmp).as_posix() for p in (tmp / "leftImg8bit" / "val").rglob("*_leftImg8bit.png"))
            from src.data.cityscapes_val import gt_path_for_cityscapes
            res["pairs_found"] = sum((tmp / gt_path_for_cityscapes(r)).is_file() for r in imgs)
            res["extracted_images"] = len(imgs)
            res["read_samples"] = []
            if data_cfg is not None and imgs:
                from src.data.cityscapes_val import CityscapesVal
                lst = tmp / "_list.txt"
                lst.write_text("\n".join(imgs) + "\n", encoding="utf-8")
                ds = CityscapesVal(tmp, lst, data_cfg)
                for k in sorted({0, len(ds) // 2, len(ds) - 1})[:max(read_samples, 0)]:
                    x, y, h = ds[k]
                    res["read_samples"].append({"image": imgs[k], "x_shape": list(x.shape), "y_shape": list(y.shape)})
    res["ok"] = (res["n_entries"] == res["n_source"] and not res["missing"] and not res["extra"] and res["sha_mismatch"] == 0
                 and res["n_backslash"] == 0 and res["n_not_whitelisted"] == 0 and res["duplicates"] == 0 and res["n_dirs"] == 0
                 and res["pairs_found"] == res["n_images"] == res["n_labels"])
    if log:
        log(f"kiểm {res['zip']}: entry={res['n_entries']} (nguồn {res['n_source']}; ảnh {res['n_images']}, nhãn {res['n_labels']}); "
            f"thiếu={len(res['missing'])} thừa={len(res['extra'])} trùng={res['duplicates']} thư mục={res['n_dirs']}; "
            f"sha256 entry khớp={res['sha_match']} lệch={res['sha_mismatch']}; entry có '\\'={res['n_backslash']}; "
            f"ngoài whitelist={res['n_not_whitelisted']}; sau giải nén: {res['pairs_found']} cặp ảnh-nhãn / {res['extracted_images']} ảnh; "
            f"đọc thử: {res['read_samples']}")
        log(f"{res['zip']}: {res['zip_bytes']} byte; sha256={res['zip_sha256']}")
        log("KẾT QUẢ KIỂM: " + ("ĐẠT" if res["ok"] else "KHÔNG ĐẠT"))
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", choices=["acdc", "cityscapes"], required=True)
    ap.add_argument("--n-per-cond", type=int, default=3, help="số ảnh data_sample mỗi điều kiện")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="chỉ đếm, không ghi zip")
    ap.add_argument("--verify", action="store_true", help="(cityscapes) kiểm zip sau khi gói; nếu zip đã có thì chỉ kiểm")
    a = ap.parse_args()
    if a.verify and a.dataset != "cityscapes":
        raise SystemExit("--verify chỉ dùng với --dataset cityscapes")

    if a.dataset == "acdc":
        p = load_paths("local")
        raw = Path(p["acdc_raw_dir"])
        rows = pack_acdc(raw / p["acdc_gt_zip"], raw / p["acdc_rgb_zip"], p["pack_output_dir"],
                         a.n_per_cond, a.seed, a.dry_run)
    else:
        p = load_paths("local")
        zip_path = Path(p["pack_output_dir"]) / CS_ZIP_NAME
        if a.verify and zip_path.exists() and not a.dry_run:
            print(f"{zip_path.name} đã có: chỉ kiểm, không ghi lại")
            rows = []
        else:
            rows = pack_cityscapes_dir(p["cityscapes_root"], p["pack_output_dir"], a.dry_run)
    if rows:
        print(f"{'zip con':<24}{'số file':>10}{'dung lượng (MB)':>18}")
        for name, n, size in rows:
            print(f"{name:<24}{n:>10}{size/1e6:>18.1f}")
    if a.verify and a.dataset == "cityscapes" and not a.dry_run:
        from src.engine.config import load_config
        res = verify_cityscapes_zip(zip_path, p["cityscapes_root"], load_config(ROOT / "configs" / "base.yaml")["data"])
        if not res["ok"]:
            raise SystemExit(3)


if __name__ == "__main__":
    main()
