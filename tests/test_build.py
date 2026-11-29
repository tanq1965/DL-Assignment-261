import os
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.models import bisenetv2
from src.models.build import (AUX_RE, build_model, classify_keys, load_eval_model, load_pretrained)

ROOT = Path(__file__).resolve().parents[1]


def _block_network(monkeypatch):
    def boom(*a, **k):
        raise OSError("mạng bị chặn trong test")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    monkeypatch.setattr(urllib.request, "urlopen", boom)


def test_build_without_network(monkeypatch):
    _block_network(monkeypatch)
    net = build_model(19, "eval")
    assert isinstance(net, bisenetv2.BiSeNetV2)
    cache = Path(torch.hub.get_dir()) / "checkpoints" / "backbone_v2.pth"
    if not cache.exists():  # chứng minh việc chặn mạng có tác dụng: dựng thẳng sẽ lỗi
        with pytest.raises(Exception):
            bisenetv2.BiSeNetV2(19, "eval")


def test_load_url_restored_even_on_error():
    orig = bisenetv2.modelzoo.load_url
    build_model(19, "eval")
    assert bisenetv2.modelzoo.load_url is orig
    with pytest.raises(Exception):
        build_model(-1, "eval")  # khởi tạo ném lỗi (số kênh âm)
    assert bisenetv2.modelzoo.load_url is orig


def test_classify_keys_on_fake_net():
    class Fake(nn.Module):
        def __init__(self):
            super().__init__()
            self.head, self.aux2, self.aux5_4, self.auxiliary = nn.Linear(1, 1), nn.Linear(1, 1), nn.Linear(1, 1), nn.Linear(1, 1)
    keys = list(Fake().state_dict())
    aux, other = classify_keys(keys)
    assert aux == ["aux2.weight", "aux2.bias", "aux5_4.weight", "aux5_4.bias"]
    assert set(other) == {"head.weight", "head.bias", "auxiliary.weight", "auxiliary.bias"}
    assert AUX_RE.match("aux3.conv.0.weight") and not AUX_RE.match("head.conv.weight")


@pytest.fixture(scope="module")
def random_ckpt(tmp_path_factory):
    net = build_model(19, "train")
    p = tmp_path_factory.mktemp("ck") / "random.pth"
    torch.save(net.state_dict(), p)
    return p


def test_train_strict_and_eval_nonstrict(random_ckpt):
    rep = load_pretrained(build_model(19, "train"), random_ckpt, strict=True)
    assert rep["missing"] == [] and rep["unexpected"] == []
    rep = load_pretrained(build_model(19, "eval"), random_ckpt, strict=False)
    assert rep["missing"] == [] and rep["unexpected_non_aux"] == []
    assert {k.split(".")[0] for k in rep["unexpected_aux"]} == {"aux2", "aux3", "aux4", "aux5_4"}


def test_strict_fails_on_mismatch(random_ckpt):
    with pytest.raises(RuntimeError):
        load_pretrained(build_model(19, "eval"), random_ckpt, strict=True)  # thừa khoá aux


def test_load_eval_model_modes(random_ckpt):
    net = load_eval_model(random_ckpt)
    assert net.aux_mode == "eval" and not net.training
    out = net(torch.zeros(1, 3, 64, 128))
    assert isinstance(out, tuple) and len(out) == 1 and out[0].shape == (1, 19, 64, 128)
    assert not any(m.training for m in net.modules())


@pytest.mark.parametrize("script", ["check_checkpoint.py", "overfit_one_batch.py", "check_batch_invariance.py"])
def test_scripts_importable(script):
    r = subprocess.run([sys.executable, "-X", "utf8", "-c",
                        f"import ast,sys; ast.parse(open(r'{ROOT / 'scripts' / script}', encoding='utf-8').read())"],
                       capture_output=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stderr


def test_head_replaced_shape():
    net = build_model(19, "train", head_mid_chan=1024)
    assert tuple(net.head.conv.conv.weight.shape) == (1024, 128, 3, 3)
    assert tuple(net.head.conv_out[1].weight.shape) == (19, 1024, 1, 1)
    assert tuple(build_model(19, "train").head.conv.conv.weight.shape) == (256, 128, 3, 3)


def test_state_dict_shapes_match_real_checkpoint():
    from pathlib import Path
    ck = Path(__file__).resolve().parents[1] / "pretrained" / "model_final_v2_city.pth"
    if not ck.exists():
        pytest.skip("pretrained/model_final_v2_city.pth khong ton tai (file bi gitignore, chi co tren may co checkpoint)")
    sd = torch.load(ck, map_location="cpu", weights_only=True)
    from src.engine.config import load_config
    hm = load_config(Path(__file__).resolve().parents[1] / "configs" / "base.yaml")["model"]["head_mid_chan"]
    msd = build_model(19, "train", head_mid_chan=hm).state_dict()
    assert set(msd) == set(sd) and len(sd) == 383
    bad = [k for k in sd if tuple(sd[k].shape) != tuple(msd[k].shape)]
    assert not bad, bad
