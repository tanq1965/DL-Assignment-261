"""Test đầu-cuối cho vòng huấn luyện FT.train_loop và hàm tổng hợp RG.summarize (mode full).
CPU, ACDC giả nhỏ, crop nhỏ; hàm đánh giá được tiêm vào (không đọc dữ liệu valid thật)."""
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_grid as RG  # noqa: E402
from src.data.acdc_dataset import ACDCDataset  # noqa: E402
from src.data.acdc_listing import gt_path_for  # noqa: E402
from src.engine import finetune as FT  # noqa: E402
from src.engine.config import load_config  # noqa: E402
from src.models.build import build_model  # noqa: E402

CFG = load_config(ROOT / "configs" / "base.yaml")
IGN = CFG["ignore_label"]
N_IMG, BATCH = 6, 2                    # 3 bước mỗi epoch
FINAL_KEYS = {"best_valid_miou", "best_epoch", "method", "lr", "seed", "gpu", "num_workers", "runtime_versions",
              "modes", "note", "done", "history"}


def make_net(seed=3):
    torch.manual_seed(seed)
    net = build_model(CFG["num_classes"], "train", CFG["model"]["head_mid_chan"])
    net.aux_mode = "eval"
    return net


def tiny_acdc(root, n=N_IMG):
    rel = []
    for k in range(n):
        r = f"rgb_anon/fog/train/GOPR0001/GOPR0001_frame_{k:06d}_rgb_anon.png"
        (root / r).parent.mkdir(parents=True, exist_ok=True)
        (root / gt_path_for(r)).parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(k)
        cv2.imwrite(str(root / r), rng.integers(0, 255, (24, 48, 3), dtype=np.uint8))
        cv2.imwrite(str(root / gt_path_for(r)), rng.integers(0, 19, (24, 48), dtype=np.uint8))
        rel.append(r)
    lst = root / "train.txt"
    lst.write_text("\n".join(rel) + "\n", encoding="utf-8")
    return ACDCDataset(root, lst, dict(CFG["data"], crop_size=[32, 64]), "train", seed=0, ignore_label=IGN)


class FakeEval:
    """Trả mIoU cố định theo thứ tự gọi; đặt mô hình về eval như đường đánh giá thật."""

    def __init__(self, values):
        self.values, self.calls = list(values), []

    def __call__(self, net, epoch):
        net.eval()
        self.calls.append(epoch)
        return self.values[len(self.calls) - 1]


def run(method, ds, out_dir, evaluate, stop_after_epoch=None, net=None):
    return FT.train_loop(net or make_net(), method, ds, out_dir, evaluate, lr=1e-3, seed=0, epochs=2, eval_epochs=[1, 2],
                         batch_size=BATCH, num_workers=0, ignore_label=IGN, device="cpu", gpu="cpu-test",
                         runtime_versions={"torch": torch.__version__}, stop_after_epoch=stop_after_epoch)


def record_steps(monkeypatch):
    """Ghi chế độ train/eval ngay lúc mỗi bước huấn luyện chạy."""
    seen = []
    orig = FT.train_step

    def wrapped(net, method, opt, x, y, ignore_label):
        seen.append({"head": net.head.training,
                     "backbone": any(m.training for p in ("detail", "segment", "bga") for m in getattr(net, p).modules()),
                     "any": any(m.training for m in net.modules())})
        return orig(net, method, opt, x, y, ignore_label)
    monkeypatch.setattr(FT, "train_step", wrapped)
    return seen


# ---------------------------------------------------------------- vòng huấn luyện
@pytest.mark.parametrize("method", ["b2", "b3"])
def test_eval_called_at_eval_epochs_and_modes_restored(tmp_path, monkeypatch, method):
    ds = tiny_acdc(tmp_path / "data")
    seen = record_steps(monkeypatch)
    ev = FakeEval([0.30, 0.31])
    run(method, ds, tmp_path / "run", ev)
    assert ev.calls == [1, 2]
    assert len(seen) == 2 * (N_IMG // BATCH)
    if method == "b3":
        assert all(s["head"] and not s["backbone"] for s in seen)   # kể cả bước ngay sau lần eval ở epoch 1
    else:
        assert not any(s["any"] for s in seen)                      # B2: toàn mạng eval suốt


@pytest.mark.parametrize("values,best_epoch", [([0.30, 0.30], 1), ([0.30, 0.31], 2), ([0.31, 0.30], 1)])
def test_best_epoch_tie_keeps_earlier(tmp_path, values, best_epoch):
    ds = tiny_acdc(tmp_path / "data")
    final = run("b3", ds, tmp_path / "run", FakeEval(values))
    assert final["best_epoch"] == best_epoch and final["best_valid_miou"] == max(values)
    saved = json.loads((tmp_path / "run" / "final.json").read_text(encoding="utf-8"))
    assert saved["best_epoch"] == best_epoch
    best = torch.load(tmp_path / "run" / "best_params.pt", map_location="cpu", weights_only=True)
    assert best["method"] == "b3" and best["meta"]["epoch"] == best_epoch


def test_last_checkpoint_each_epoch_and_final_fields(tmp_path, monkeypatch):
    ds = tiny_acdc(tmp_path / "data")
    epochs_saved = []
    orig = FT.save_atomic

    def spy(obj, path):
        if Path(path).name == "last.pt":
            epochs_saved.append(obj["epoch"])
        return orig(obj, path)
    monkeypatch.setattr(FT, "save_atomic", spy)
    final = run("b2", ds, tmp_path / "run", FakeEval([0.30, 0.31]))
    assert epochs_saved == [1, 2]                                   # last.pt sau mỗi epoch
    saved = json.loads((tmp_path / "run" / "final.json").read_text(encoding="utf-8"))
    assert FINAL_KEYS <= set(saved) and saved == json.loads(json.dumps(final))
    assert saved["done"] is True and saved["method"] == "b2" and saved["lr"] == 1e-3 and saved["seed"] == 0
    assert saved["gpu"] == "cpu-test" and saved["num_workers"] == 0
    assert saved["modes"] == {"bn": "eval", "dropout": "off"}
    assert "valid" in saved["note"] and "lạc quan" in saved["note"]
    assert saved["history"] == [{"epoch": 1, "miou": 0.30}, {"epoch": 2, "miou": 0.31}]


@pytest.mark.parametrize("method", ["b2", "b3"])
def test_resume_after_interruption_is_bit_identical(tmp_path, monkeypatch, method):
    ds = tiny_acdc(tmp_path / "data")
    # liền mạch
    netA = make_net()
    fa = run(method, ds, tmp_path / "A", FakeEval([0.30, 0.31]), net=netA)
    # ngắt sau epoch 1 rồi chạy lại bằng mô hình mới dựng
    first = run(method, ds, tmp_path / "B", FakeEval([0.30, 0.31]), stop_after_epoch=1)
    assert first is None and (tmp_path / "B" / "last.pt").exists() and not (tmp_path / "B" / "final.json").exists()
    seen = record_steps(monkeypatch)
    ev2 = FakeEval([0.31])
    netB = make_net()
    fb = run(method, ds, tmp_path / "B", ev2, net=netB)
    assert ev2.calls == [2] and len(seen) == N_IMG // BATCH          # chỉ chạy epoch 2
    assert fb["best_epoch"] == fa["best_epoch"] and fb["best_valid_miou"] == fa["best_valid_miou"]
    assert fb["history"] == fa["history"]
    names = FT.expected_trainable_names(netA, method)
    sa, sb = netA.state_dict(), netB.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in names)            # tham số train bằng từng bit
    if method == "b3":
        for k in ("head.conv.bn.running_mean", "head.conv.bn.running_var", "head.conv.bn.num_batches_tracked"):
            assert torch.equal(sa[k], sb[k]), k


def test_finished_run_is_not_rerun(tmp_path, monkeypatch):
    ds = tiny_acdc(tmp_path / "data")
    run("b2", ds, tmp_path / "run", FakeEval([0.30, 0.31]))
    seen = record_steps(monkeypatch)
    ev = FakeEval([])
    final = run("b2", ds, tmp_path / "run", ev)
    assert seen == [] and ev.calls == [] and final["done"] is True


# ---------------------------------------------------------------- tổng hợp mode full
def _final(out, method, lr, seed, miou):
    d = Path(out) / FT.run_id(method, lr, seed)
    d.mkdir(parents=True, exist_ok=True)
    (d / "final.json").write_text(json.dumps({"best_valid_miou": miou, "done": True}), encoding="utf-8")


def test_summarize_mean_std_ddof1_and_choice(tmp_path):
    for s, m in enumerate([0.30, 0.32, 0.31]):
        _final(tmp_path, "b2", 1e-3, s, m)
    for s, m in enumerate([0.29, 0.30, 0.31]):
        _final(tmp_path, "b2", 1e-4, s, m)
    r = RG.summarize(tmp_path, "b2", [1e-3, 1e-4], [0, 1, 2], 0.001)
    assert r["ddof"] == 1 and r["missing"] == []
    assert r["per_lr"][1e-3]["mean"] == pytest.approx(0.31) and r["per_lr"][1e-3]["std"] == pytest.approx(0.01)
    assert r["per_lr"][1e-4]["mean"] == pytest.approx(0.30) and r["per_lr"][1e-4]["std"] == pytest.approx(0.01)
    assert r["per_lr"][1e-3]["mious"] == [0.30, 0.32, 0.31] and r["per_lr"][1e-3]["n"] == 3
    assert r["chosen_lr"] == 1e-3


@pytest.mark.parametrize("a,b,chosen", [([0.3005, 0.3005, 0.3005], [0.3000, 0.3000, 0.3000], 1e-4),
                                        ([0.3000, 0.3000, 0.3000], [0.3009, 0.3009, 0.3009], 1e-4),
                                        ([0.3011, 0.3011, 0.3011], [0.3000, 0.3000, 0.3000], 1e-3)])
def test_summarize_tie_within_0001_picks_smaller_lr_both_directions_and_above_threshold(tmp_path, a, b, chosen):
    # hai ca đầu: chênh trung bình <= 0,001 (hoà) -> LR nhỏ hơn; ca cuối: chênh 0,0011 > 0,001 -> LR có trung bình cao hơn
    for s in range(3):
        _final(tmp_path, "b3", 1e-3, s, a[s])
        _final(tmp_path, "b3", 1e-4, s, b[s])
    assert RG.summarize(tmp_path, "b3", [1e-3, 1e-4], [0, 1, 2], 0.001)["chosen_lr"] == chosen


def test_summarize_missing_run_reported_and_no_choice(tmp_path):
    for s in range(3):
        _final(tmp_path, "b2", 1e-3, s, 0.30)
    for s in (0, 2):
        _final(tmp_path, "b2", 1e-4, s, 0.40)
    r = RG.summarize(tmp_path, "b2", [1e-3, 1e-4], [0, 1, 2], 0.001)
    assert r["missing"] == [FT.run_id("b2", 1e-4, 1)] and r["chosen_lr"] is None


def test_grid_default_mode_is_full():
    assert load_config(ROOT / "configs" / "train_grid_b2b3.yaml")["mode"] == "full"


# ---------------------------------------------------------------- eval nạp model.finetuned chỉ với weights_only=True
class NotATensor:
    pass


class Log:
    def __init__(self):
        self.lines = []

    def log(self, m):
        self.lines.append(m)


def test_eval_finetuned_rejects_pickled_objects(tmp_path):
    import eval_model as EM
    net = make_net()
    FT.select_trainable(net, "b2")
    f = tmp_path / "evil.pt"
    torch.save({"method": "b2", "state": FT.trainable_state(net, "b2"), "meta": {"x": NotATensor()}}, f)
    with pytest.raises(pickle.UnpicklingError):       # weights_only=True từ chối đối tượng không phải tensor/kiểu cơ bản
        EM.maybe_load_finetuned(make_net(), {"model": {"finetuned": str(f)}}, Log())
