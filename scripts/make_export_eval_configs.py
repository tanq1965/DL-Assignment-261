"""Sinh config eval cho eval_p1 (worktree nhánh final) với tên chạy theo run_id: valid_<id>, test406_<id>,
testclean267_<id>. Mỗi config sinh ra là bản chép của config gốc của Trí, CHỈ đổi dòng `name:` (comment giữ
nguyên); lúc sinh kiểm lại bằng YAML rằng mọi khoá khác y hệt, sai thì dừng, không ghi gì.

  python -X utf8 scripts/make_export_eval_configs.py --worktree ../wt_final --ids b2_lr1e-3_s0 b1_adabn_exact

Nguồn (trong worktree): configs/p1/eval_p1_acdc_valid.yaml, configs/final/eval_official_acdc_val406.yaml,
configs/final/eval_test_clean267.yaml, và (chỉ khi --kinds cityscapes) configs/p1/eval_p1_cityscapes.yaml. Ra: <worktree>/configs/final/generated/<tiền_tố>_<id>.yaml. Không ghi đè.
Chỉ tạo file; không đọc dữ liệu ảnh, không chạy eval.
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.config import load_config  # noqa: E402

SOURCES = {                      # tiền tố tên -> config gốc (tương đối so với worktree)
    "valid": "configs/p1/eval_p1_acdc_valid.yaml",
    "test406": "configs/final/eval_official_acdc_val406.yaml",
    "testclean267": "configs/final/eval_test_clean267.yaml",
    "cityscapes": "configs/p1/eval_p1_cityscapes.yaml",
}
DEFAULT_KINDS = ("valid", "test406", "testclean267")     # mặc định như trước; cityscapes phải chọn bằng --kinds
NAME_RE = re.compile(r"^(name:[ \t]*)([^\s#]+)", re.MULTILINE)
SAFE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")


def render_config(src, new_name):
    """Nội dung config = file gốc với giá trị `name` đổi thành new_name. ValueError nếu tên không an toàn, thiếu
    hoặc có nhiều dòng `name:`, hoặc kết quả khác gốc ở khoá nào ngoài `name`."""
    if not SAFE_RE.match(new_name or ""):
        raise ValueError(f"tên không hợp lệ: {new_name!r}")
    src = Path(src)
    text = src.read_bytes().decode("utf-8")
    if len(NAME_RE.findall(text)) != 1:
        raise ValueError(f"{src}: cần đúng một dòng 'name:'")
    out = NAME_RE.sub(lambda m: m.group(1) + new_name, text, count=1)
    tmp = src.with_name(src.name + ".chk.tmp")
    try:
        tmp.write_bytes(out.encode("utf-8"))
        a, b = load_config(src), load_config(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    if b.get("name") != new_name or {k: v for k, v in a.items() if k != "name"} != {k: v for k, v in b.items() if k != "name"}:
        raise ValueError(f"{src}: config sinh ra khác gốc ở khoá ngoài 'name'")
    return out


def generate(worktree, ids, kinds=DEFAULT_KINDS):
    """Ghi một config cho mỗi (id, loại) vào <worktree>/configs/final/generated/ (mặc định 3 loại: valid, test406,
    testclean267). Kiểm mọi thứ (loại, nguồn, ghi đè) TRƯỚC khi ghi."""
    for k in kinds:
        if k not in SOURCES:
            raise ValueError(f"loại config không hỗ trợ: {k!r} (có: {', '.join(SOURCES)})")
    wt = Path(worktree)
    gen = wt / "configs" / "final" / "generated"
    plan = []
    for i in ids:
        for pre in kinds:
            rel = SOURCES[pre]
            dst = gen / f"{pre}_{i}.yaml"
            if dst.exists():
                raise FileExistsError(f"từ chối ghi đè {dst}")
            plan.append((dst, render_config(wt / rel, f"{pre}_{i}")))
    gen.mkdir(parents=True, exist_ok=True)
    for dst, text in plan:
        dst.write_bytes(text.encode("utf-8"))
    return [d for d, _ in plan]


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--kinds", nargs="+", default=list(DEFAULT_KINDS), choices=list(SOURCES),
                    help="loại config cần sinh (mặc định: valid test406 testclean267)")
    a = ap.parse_args(argv)
    for p in generate(a.worktree, a.ids, a.kinds):
        print(p)


if __name__ == "__main__":
    main()
