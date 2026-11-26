"""Phân tích đường dẫn ACDC (dùng cho listing, whitelist và splits).

Cấu trúc (từ data_lists/):
  ảnh: rgb_anon/<cond>/<split>/<seq>/<stem>_rgb_anon.png
  nhãn: gt/<cond>/<split>/<seq>/<stem>_gt_labelTrainIds.png
"""
import re

CONDITIONS = ("fog", "night", "rain", "snow")
_COND = "|".join(CONDITIONS)

# Whitelist: chỉ train/val, không test, không *_ref.
RGB_RE = re.compile(rf"^rgb_anon/(?P<cond>{_COND})/(?P<split>train|val)/(?P<seq>[^/]+)/(?P<stem>[^/]+)_rgb_anon\.png$")
GT_RE = re.compile(rf"^gt/(?P<cond>{_COND})/(?P<split>train|val)/(?P<seq>[^/]+)/(?P<stem>[^/]+)_gt_labelTrainIds\.png$")


def parse_rgb(path: str):
    """Trả về dict(cond, split, seq, stem, path) hoặc None nếu không thuộc whitelist."""
    m = RGB_RE.match(path)
    return None if m is None else {**m.groupdict(), "path": path}


_RUN_RE = re.compile(r"^(?:GOPR|GP\d\d)(\d{4})$")


def run_id(seq: str) -> str:
    """ID lần quay từ tên thư mục GoPro: GOPRxxxx (chương đầu) hoặc GPnnxxxx (chương nn) -> xxxx."""
    m = _RUN_RE.match(seq)
    if m is None:
        raise ValueError(f"Tên sequence không theo quy ước GoPro: {seq}")
    return m[1]


def gt_path_for(rgb_path: str) -> str:
    m = RGB_RE.match(rgb_path)
    if m is None:
        raise ValueError(f"Không phải đường dẫn ảnh ACDC hợp lệ: {rgb_path}")
    return f"gt/{m['cond']}/{m['split']}/{m['seq']}/{m['stem']}_gt_labelTrainIds.png"


def read_listing(path):
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\r\n") for l in f if l.strip()]
