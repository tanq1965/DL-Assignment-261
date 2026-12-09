"""Test cho scripts/export_full_state.py (xuất state_dict đầy đủ cho eval_p1 của nhánh final) và
scripts/make_export_eval_configs.py (sinh config eval chỉ khác khoá `name`).

Không cần dữ liệu thật, GPU hay runs/: checkpoint "gốc" là state_dict của build_model khởi tạo ngẫu nhiên.
Mô hình tham chiếu = cách nạp sẵn có của eval_model.py (load_eval_model + FT.load_finetuned / load_bn_stats).
Cách nạp của eval_p1 (build_model + load_pretrained + load_state_dict strict) được tái hiện trong load_like_eval_p1."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_full_state as EX  # noqa: E402
import make_export_eval_configs as MC  # noqa: E402
from src.engine import finetune as FT  # noqa: E402
from src.engine.adabn import BN_KEYS, bn_modules, extract_bn_stats, load_bn_stats, save_bn_stats  # noqa: E402
from src.engine.config import load_config  # noqa: E402
from src.models.build import build_model, load_eval_model, load_pretrained  # noqa: E402

CFG = load_config(ROOT / "configs" / "base.yaml")
HM, NC = CFG["model"]["head_mid_chan"], CFG["num_classes"]
HEAD_BN = ("head.conv.bn.running_mean", "head.conv.bn.running_var", "head.conv.bn.num_batches_tracked")


def fake_image(seed=0):
    return torch.randn(1, 3, 64, 128, generator=torch.Generator().manual_seed(seed))


@pytest.fixture()
def pretrained(tmp_path):
    """Checkpoint gốc giả: state_dict ngẫu nhiên của mô hình ở aux_mode='train' (62 BN, có 4 đầu phụ)."""
    torch.manual_seed(1)
    net = build_model(NC, "train", HM)
    for m in bn_modules(net).values():          # thống kê BN khác giá trị khởi tạo mặc định
        m.running_mean.normal_()
        m.running_var.uniform_(0.5, 2.0)
    p = tmp_path / "pretrained.pth"
    torch.save(net.state_dict(), p)
    return p


def perturbed_best_params(pretrained, method):
    """best_params.pt giả đúng định dạng finetune.py: {"method","state","meta"}; tham số train bị làm nhiễu."""
    net = load_eval_model(pretrained, NC, HM)
    FT.select_trainable(net, method)
    params = dict(net.named_parameters())
    with torch.no_grad():
        for k in FT.expected_trainable_names(net, method):
            params[k].add_(0.1)
        if method == "b3":                       # buffer BN của head cũng đổi (running stats cập nhật khi train)
            sd = net.state_dict()
            sd["head.conv.bn.running_mean"].add_(0.5)
            sd["head.conv.bn.running_var"].mul_(1.5)
            sd["head.conv.bn.num_batches_tracked"].fill_(7)
    return {"method": method, "state": FT.trainable_state(net, method), "meta": {"epoch": 4, "run_id": "x"}}


def load_like_eval_p1(pretrained, exported):
    """Tái hiện scripts/p1/eval_p1_weather_consistency.py:load_trained_model của nhánh final."""
    net = build_model(NC, "train", HM)
    load_pretrained(net, pretrained, strict=True)
    net.load_state_dict(torch.load(exported, map_location="cpu", weights_only=True), strict=True)
    net.aux_mode = "eval"
    net.eval()
    return net


@torch.no_grad()
def logits(net, x):
    net.eval()
    return net(x)[0]


# ---------------------------------------------------------------- B2 / B3
@pytest.mark.parametrize("method", ["b2", "b3"])
def test_export_finetuned_keys_values_and_logits(pretrained, tmp_path, method):
    obj = perturbed_best_params(pretrained, method)
    bp = tmp_path / "best_params.pt"
    torch.save(obj, bp)
    sd = EX.export_full_state(pretrained, best_params=bp, n_classes=NC, head_mid_chan=HM)
    ref_keys = list(build_model(NC, "train", HM).state_dict().keys())
    assert list(sd.keys()) == ref_keys                                   # đủ khoá, gồm đầu phụ, đúng thứ tự
    orig = torch.load(pretrained, map_location="cpu", weights_only=True)
    for k, v in sd.items():
        if k in obj["state"]:
            assert torch.equal(v, obj["state"][k]), k                    # phần train lấy từ best_params
        else:
            assert torch.equal(v, orig[k]), k                            # phần còn lại bằng checkpoint gốc
    expected_keys = FT._state_keys(load_eval_model(pretrained, NC, HM), method)
    assert set(obj["state"]) == expected_keys
    if method == "b3":
        assert all(k in obj["state"] for k in HEAD_BN)                   # buffer BN của head đến từ best_params
        assert int(sd["head.conv.bn.num_batches_tracked"]) == 7
        assert not torch.equal(sd["head.conv.bn.running_mean"], orig["head.conv.bn.running_mean"])
    out = tmp_path / "full_state_dict.pt"
    EX.save_state(sd, out)
    # nạp lại strict, weights_only
    net = build_model(NC, "train", HM)
    net.load_state_dict(torch.load(out, map_location="cpu", weights_only=True), strict=True)
    # đầu ra: cách eval_p1 nạp file xuất == cách eval_model.py nạp finetuned
    ref = load_eval_model(pretrained, NC, HM)
    FT.load_finetuned(ref, obj["state"], method)
    x = fake_image()
    assert torch.equal(logits(load_like_eval_p1(pretrained, out), x), logits(ref, x))


def test_export_finetuned_changes_something(pretrained, tmp_path):
    """Kiểm lành mạnh: B2 xuất ra khác checkpoint gốc ở tham số BN (không phải bản sao gốc)."""
    obj = perturbed_best_params(pretrained, "b2")
    bp = tmp_path / "bp.pt"
    torch.save(obj, bp)
    sd = EX.export_full_state(pretrained, best_params=bp, n_classes=NC, head_mid_chan=HM)
    orig = torch.load(pretrained, map_location="cpu", weights_only=True)
    diff = [k for k in sd if not torch.equal(sd[k], orig[k])]
    assert diff and all(k.endswith((".weight", ".bias")) for k in diff)


def test_export_rejects_bad_best_params(pretrained, tmp_path):
    obj = perturbed_best_params(pretrained, "b3")
    obj["state"].pop("head.conv.bn.weight")
    bp = tmp_path / "bp.pt"
    torch.save(obj, bp)
    with pytest.raises(RuntimeError):
        EX.export_full_state(pretrained, best_params=bp, n_classes=NC, head_mid_chan=HM)


# ---------------------------------------------------------------- B1 (bn_stats)
def make_bn_stats_file(pretrained, tmp_path):
    net = load_eval_model(pretrained, NC, HM)
    for i, m in enumerate(bn_modules(net).values()):
        m.running_mean.add_(0.3 + i * 0.001)
        m.running_var.mul_(1.2)
        m.num_batches_tracked.fill_(75)
    p = tmp_path / "bn_stats.pt"
    save_bn_stats(extract_bn_stats(net), p, meta={"method": "exact"})
    return p


def test_export_bn_stats_only_buffers_change_and_logits_match(pretrained, tmp_path):
    bn = make_bn_stats_file(pretrained, tmp_path)
    sd = EX.export_full_state(pretrained, bn_stats=bn, n_classes=NC, head_mid_chan=HM)
    orig = torch.load(pretrained, map_location="cpu", weights_only=True)
    assert list(sd.keys()) == list(orig.keys())
    bn_buf = {f"{n}.{k}" for n in bn_modules(build_model(NC, "train", HM)) for k in BN_KEYS}
    changed = {k for k in sd if not torch.equal(sd[k], orig[k])}
    assert changed and changed <= bn_buf                                  # chỉ buffer BN đổi
    assert all(torch.equal(sd[k], orig[k]) for k in sd if k not in bn_buf)  # mọi tham số khác bằng gốc
    out = tmp_path / "full_state_dict.pt"
    EX.save_state(sd, out)
    ref = load_eval_model(pretrained, NC, HM)
    load_bn_stats(ref, bn)                                               # đúng cách eval_model.maybe_load_bn_stats làm
    x = fake_image(3)
    assert torch.equal(logits(load_like_eval_p1(pretrained, out), x), logits(ref, x))


def test_export_bn_stats_strict_names(pretrained, tmp_path):
    bn = make_bn_stats_file(pretrained, tmp_path)
    obj = torch.load(bn, map_location="cpu", weights_only=True)
    obj["bn_stats"].pop(next(iter(obj["bn_stats"])))
    bad = tmp_path / "bad.pt"
    torch.save(obj, bad)
    with pytest.raises(RuntimeError):
        EX.export_full_state(pretrained, bn_stats=bad, n_classes=NC, head_mid_chan=HM)


# ---------------------------------------------------------------- ghi file / CLI
def test_save_state_refuses_overwrite_and_leaves_no_tmp(pretrained, tmp_path):
    sd = torch.load(pretrained, map_location="cpu", weights_only=True)
    out = tmp_path / "sub" / "full_state_dict.pt"
    sha = EX.save_state(sd, out)
    assert out.is_file() and len(sha) == 64 and not list(out.parent.glob("*.tmp"))
    with pytest.raises(FileExistsError):
        EX.save_state(sd, out)


def test_cli_run_dir_and_bn_stats_mutually_exclusive():
    with pytest.raises(SystemExit):
        EX.parse_args(["--run-dir", "a", "--bn-stats", "b"])
    with pytest.raises(SystemExit):
        EX.parse_args([])


def test_default_out_paths(tmp_path):
    root = tmp_path
    assert EX.default_out(root, run_dir=Path("D:/x/train_out/e20/b2_lr1e-3_s0"), bn_stats=None) \
        == root / "runs" / "exports" / "e20" / "b2_lr1e-3_s0" / "full_state_dict.pt"
    assert EX.default_out(root, run_dir=None, bn_stats=Path("runs/bn_stats/b1_adabn_exact/bn_stats.pt")) \
        == root / "runs" / "exports" / "b1_adabn_exact" / "full_state_dict.pt"


def test_default_out_is_outside_train_out_and_bn_stats(tmp_path):
    out = EX.default_out(tmp_path, run_dir=Path("any/e20/b3_lr1e-2_s2"), bn_stats=None)
    assert "bn_stats" not in out.parts and "train_out" not in out.parts


# ---------------------------------------------------------------- config eval sinh ra: chỉ khác `name`
VALID_TXT = "# ghi chú giữ nguyên\nname: eval_p1_acdc_valid\ndataset: acdc_valid\nlist: splits/acdc_valid.txt\nbatch_size: 1\n"
T406_TXT = "name: eval_official_acdc_val406   # ghi chú\ndataset: acdc_valid\nroot_key: acdc_test_root\nlist: splits/x.txt\n"


def test_generated_config_differs_only_in_name(tmp_path):
    src = tmp_path / "base.yaml"
    src.write_text(VALID_TXT, encoding="utf-8")
    text = MC.render_config(src, "valid_b2_lr1e-3_s0")
    out = tmp_path / "gen.yaml"
    out.write_text(text, encoding="utf-8")
    a, b = load_config(src), load_config(out)
    assert b["name"] == "valid_b2_lr1e-3_s0" and a["name"] != b["name"]
    assert {k: v for k, v in a.items() if k != "name"} == {k: v for k, v in b.items() if k != "name"}
    assert "# ghi chú giữ nguyên" in text                                # comment còn nguyên


def test_render_handles_trailing_comment(tmp_path):
    src = tmp_path / "t.yaml"
    src.write_text(T406_TXT, encoding="utf-8")
    assert load_config_text(MC.render_config(src, "test406_b1_adabn_exact"), tmp_path)["name"] == "test406_b1_adabn_exact"


def load_config_text(text, tmp_path):
    p = tmp_path / "tmp_cfg.yaml"
    p.write_text(text, encoding="utf-8")
    return load_config(p)


def test_render_rejects_missing_name_and_bad_id(tmp_path):
    src = tmp_path / "t.yaml"
    src.write_text("dataset: acdc_valid\n", encoding="utf-8")
    with pytest.raises(ValueError):
        MC.render_config(src, "valid_x")
    src.write_text(VALID_TXT, encoding="utf-8")
    for bad in ("", "a b", "../x", "a/b", "a:b"):
        with pytest.raises(ValueError):
            MC.render_config(src, bad)


def test_generate_all_names_and_ids(tmp_path):
    wt = tmp_path / "wt"
    (wt / "configs" / "final").mkdir(parents=True)
    (wt / "configs" / "p1").mkdir(parents=True)
    (wt / "configs" / "p1" / "eval_p1_acdc_valid.yaml").write_text(VALID_TXT, encoding="utf-8")
    (wt / "configs" / "final" / "eval_official_acdc_val406.yaml").write_text(T406_TXT, encoding="utf-8")
    (wt / "configs" / "final" / "eval_test_clean267.yaml").write_text(
        "name: testclean267\ndataset: acdc_valid\nroot_key: acdc_test_root\nlist: splits/acdc_test_clean.txt\n", encoding="utf-8")
    ids = ["b2_lr1e-3_s0", "b3_lr1e-3_s1", "b1_adabn_exact"]
    written = MC.generate(wt, ids)
    assert len(written) == 9
    gen = wt / "configs" / "final" / "generated"
    for i in ids:
        for pre in ("valid", "test406", "testclean267"):
            assert load_config(gen / f"{pre}_{i}.yaml")["name"] == f"{pre}_{i}"


def test_generate_refuses_overwrite(tmp_path):
    wt = tmp_path / "wt"
    (wt / "configs" / "final").mkdir(parents=True)
    (wt / "configs" / "p1").mkdir(parents=True)
    (wt / "configs" / "p1" / "eval_p1_acdc_valid.yaml").write_text(VALID_TXT, encoding="utf-8")
    (wt / "configs" / "final" / "eval_official_acdc_val406.yaml").write_text(T406_TXT, encoding="utf-8")
    (wt / "configs" / "final" / "eval_test_clean267.yaml").write_text("name: t\ndataset: acdc_valid\n", encoding="utf-8")
    MC.generate(wt, ["b1_adabn_exact"])
    with pytest.raises(FileExistsError):
        MC.generate(wt, ["b1_adabn_exact"])


# ---------------------------------------------------------------- loại config cityscapes (--kinds)
CITY_TXT = "# cityscapes\nname: eval_p1_cityscapes\ndataset: cityscapes_val\nlist: splits/cityscapes_val.txt\nexpected_n_images: 500\n"


def make_wt(tmp_path, with_city=True):
    wt = tmp_path / "wt"
    (wt / "configs" / "final").mkdir(parents=True)
    (wt / "configs" / "p1").mkdir(parents=True)
    (wt / "configs" / "p1" / "eval_p1_acdc_valid.yaml").write_text(VALID_TXT, encoding="utf-8")
    (wt / "configs" / "final" / "eval_official_acdc_val406.yaml").write_text(T406_TXT, encoding="utf-8")
    (wt / "configs" / "final" / "eval_test_clean267.yaml").write_text("name: t\ndataset: acdc_valid\n", encoding="utf-8")
    if with_city:
        (wt / "configs" / "p1" / "eval_p1_cityscapes.yaml").write_text(CITY_TXT, encoding="utf-8")
    return wt


def test_generate_default_kinds_unchanged_and_needs_no_cityscapes_source(tmp_path):
    wt = make_wt(tmp_path, with_city=False)
    written = MC.generate(wt, ["b1_adabn_exact"])
    assert sorted(p.name for p in written) == ["test406_b1_adabn_exact.yaml", "testclean267_b1_adabn_exact.yaml",
                                               "valid_b1_adabn_exact.yaml"]


def test_generate_kinds_cityscapes_only_differs_in_name(tmp_path):
    wt = make_wt(tmp_path)
    ids = ["b2_lr3e-3_s0", "b1_adabn_exact"]
    written = MC.generate(wt, ids, kinds=["cityscapes"])
    assert sorted(p.name for p in written) == ["cityscapes_b1_adabn_exact.yaml", "cityscapes_b2_lr3e-3_s0.yaml"]
    src = load_config(wt / "configs" / "p1" / "eval_p1_cityscapes.yaml")
    for i in ids:
        out = load_config(wt / "configs" / "final" / "generated" / f"cityscapes_{i}.yaml")
        assert out["name"] == f"cityscapes_{i}"
        assert {k: v for k, v in out.items() if k != "name"} == {k: v for k, v in src.items() if k != "name"}
    assert "# cityscapes" in (wt / "configs" / "final" / "generated" / "cityscapes_b1_adabn_exact.yaml").read_text(encoding="utf-8")


def test_generate_kinds_does_not_touch_existing_other_kinds(tmp_path):
    wt = make_wt(tmp_path)
    MC.generate(wt, ["b1_adabn_exact"])                     # 3 loại cũ đã có
    MC.generate(wt, ["b1_adabn_exact"], kinds=["cityscapes"])   # thêm loại mới, không đụng file cũ
    with pytest.raises(FileExistsError):
        MC.generate(wt, ["b1_adabn_exact"], kinds=["cityscapes"])


def test_generate_rejects_unknown_kind(tmp_path):
    wt = make_wt(tmp_path)
    with pytest.raises(ValueError):
        MC.generate(wt, ["b1_adabn_exact"], kinds=["test_secret"])
