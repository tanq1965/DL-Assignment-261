"""AdaBN: ước lượng lại thống kê BatchNorm trên dữ liệu miền đích KHÔNG nhãn. Không tham số nào được train.

Phương pháp dùng: B1 CHÍNH = adapt_momentum (momentum=None, một lượt); độ nhạy "pooled1" =
adapt_momentum_pooled1: cùng MỘT lượt đó, hook thêm cộng dồn mean/phương sai gộp chính xác (không đổi hành vi BN).

Phương pháp KHÔNG dùng (còn trong mã và test, KHÔNG đưa vào adapt_bn.py):
  pooled   (lặp điểm bất động; không hội tụ trong thử nghiệm sơ bộ trên 12 ảnh (phương sai tương đối nổ từ 1e10), không dùng): thống kê GỘP CHÍNH XÁC. Lượt t: mọi BN ở eval với thống kê hiện
           tại (lượt 0 = checkpoint); forward_pre_hook trên mỗi BN thuộc đường forward cộng dồn theo kênh bằng
           float64, ổn định số (trừ giá trị tham chiếu theo kênh = running_mean đầu lượt trước khi cộng tổng và
           tổng bình phương), trên MỌI điểm ảnh của mọi ảnh (trọng số theo số điểm ảnh): mean gộp, phương sai
           gộp KHÔNG chệch (n-1). Cuối lượt gán làm thống kê cho lượt t+1. Dừng khi
           max_tương_đối |var_t - var_{t-1}| / (var_{t-1} + eps_BN) < tol (eps_BN = BN.eps, tránh chia 0 với kênh
           var = 0), tối đa max_passes lượt.
  momentum (độ nhạy): reset thống kê, momentum=None (trung bình tích luỹ của thống kê TỪNG BATCH), BN ở train mode,
           phần còn lại eval, một lượt. Phương sai = trung bình phương sai từng batch (nhỏ hơn phương sai gộp
           khi trung bình các batch khác nhau).

Chỉ BN nằm trên đường forward ở aux_mode='eval' (không thuộc aux2/aux3/aux4/aux5_4) được cập nhật; BN của đầu
aux giữ giá trị checkpoint.

Quy ước num_batches_tracked: sau thích nghi, mọi BN được cập nhật có num_batches_tracked = số batch của lượt cuối
(với pooled: lượt cuối cùng; với momentum: lượt duy nhất). Giá trị này KHÔNG ảnh hưởng suy luận (eval chỉ dùng
running_mean/running_var); BN aux giữ nguyên.
"""
import hashlib
import os
import time
from pathlib import Path

import torch
from torch.nn.modules.batchnorm import _BatchNorm

from src.data.transforms import resize_for_model
from src.models.build import AUX_RE

BN_KEYS = ("running_mean", "running_var", "num_batches_tracked")


def bn_modules(net):
    return {n: m for n, m in net.named_modules() if isinstance(m, _BatchNorm)}


def forward_bn_names(net):
    """BN trên đường forward ở aux_mode='eval' = mọi BN không thuộc đầu aux (bisenetv2.py:339-346)."""
    return [n for n in bn_modules(net) if not AUX_RE.match(n)]


def extract_bn_stats(net):
    return {n: {k: getattr(m, k).detach().clone().cpu() for k in BN_KEYS} for n, m in bn_modules(net).items()}


def stats_equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[n][k], b[n][k]) for n in a for k in BN_KEYS)


def max_abs_rel_diff(a, b):
    """max theo mọi tensor của max|a-b| / max(max|a|, 1e-12) (chuẩn hoá theo từng tensor)."""
    worst = 0.0
    for n in a:
        for k in ("running_mean", "running_var"):
            x, y = a[n][k].double(), b[n][k].double()
            worst = max(worst, float((x - y).abs().max() / max(float(x.abs().max()), 1e-12)))
    return worst


def unchanged_modules(new, ref):
    """Tên các BN có running_mean và running_var giống hệt ref."""
    return [n for n in new if torch.equal(new[n]["running_mean"], ref[n]["running_mean"])
            and torch.equal(new[n]["running_var"], ref[n]["running_var"])]


def load_bn_stats(net, source):
    """Nạp thống kê BN (dict hoặc đường dẫn .pt) vào net. Strict: tập tên BN phải trùng khít, shape khớp."""
    if not isinstance(source, dict):
        source = torch.load(source, map_location="cpu", weights_only=True)["bn_stats"]
    mods = bn_modules(net)
    if set(mods) != set(source):
        raise RuntimeError(f"bn_stats không khớp tập BN: thiếu={sorted(set(mods) - set(source))[:5]} "
                           f"thừa={sorted(set(source) - set(mods))[:5]}")
    with torch.no_grad():
        for n, m in mods.items():
            for k in BN_KEYS:
                t = getattr(m, k)
                if t.shape != source[n][k].shape:
                    raise RuntimeError(f"shape lệch ở {n}.{k}: {tuple(t.shape)} vs {tuple(source[n][k].shape)}")
                t.copy_(source[n][k].to(t.device, t.dtype))


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def save_bn_stats(net_or_stats, path, meta=None):
    """Ghi file tạm rồi đổi tên; TỪ CHỐI ghi đè nếu file đã tồn tại. Trả về sha256."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"từ chối ghi đè {path}")
    stats = net_or_stats if isinstance(net_or_stats, dict) else extract_bn_stats(net_or_stats)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"bn_stats": stats, "meta": meta or {}}, tmp)
    os.replace(tmp, path)
    return sha256_file(path)


def make_prepare(device, input_size, divisor, align_corners):
    """Cùng bước resize/làm tròn bội 32 như predict_labels (predict.py:27)."""
    def prepare(x):
        return resize_for_model(x.to(device), input_size, divisor, align_corners)
    return prepare


@torch.no_grad()
def _pooled_pass(net, batches, names, prepare, guard=None, chunk=16):
    mods = bn_modules(net)
    refs = {n: mods[n].running_mean.detach().double().clone() for n in names}
    acc = {n: {"s1": torch.zeros_like(refs[n]), "s2": torch.zeros_like(refs[n]), "n": 0, "calls": 0} for n in names}

    def make_hook(n):
        def hook(mod, args):
            x = args[0]
            a, ref = acc[n], refs[n]
            for c0 in range(0, x.shape[1], chunk):
                c1 = min(c0 + chunk, x.shape[1])
                d = x[:, c0:c1].double() - ref[c0:c1].view(1, -1, 1, 1)
                a["s1"][c0:c1] += d.sum(dim=(0, 2, 3))
                a["s2"][c0:c1] += (d * d).sum(dim=(0, 2, 3))
            a["n"] += x.shape[0] * x.shape[2] * x.shape[3]
            a["calls"] += 1
        return hook

    handles = [mods[n].register_forward_pre_hook(make_hook(n)) for n in names]
    n_batches = 0
    try:
        for x in batches:
            net(prepare(x))
            n_batches += 1
            if guard is not None:
                guard.check(n_batches)
    finally:
        for h in handles:
            h.remove()
    out = {}
    for n in names:
        a = acc[n]
        if a["calls"] != n_batches:
            raise RuntimeError(f"BN {n} được gọi {a['calls']} lần, kỳ vọng {n_batches}")
        nn_ = a["n"]
        m1 = a["s1"] / nn_
        var = (a["s2"] / nn_ - m1 * m1) * (nn_ / (nn_ - 1))  # không chệch (n-1)
        out[n] = (refs[n] + m1, var.clamp_min(0.0), nn_)
    return out, n_batches


def adapt_pooled(net, make_batches, prepare, max_passes=5, tol=1e-3, guard=None, log=None, names=None):
    """Lặp điểm bất động. make_batches() trả iterable MỚI các batch ảnh [N,3,H,W] (CPU) mỗi lượt.
    Trả về (danh sách thông tin từng lượt, converged)."""
    net.eval()
    names = names if names is not None else forward_bn_names(net)
    mods = bn_modules(net)
    passes, converged = [], False
    for t in range(1, max_passes + 1):
        t0 = time.perf_counter()
        prev = {n: (mods[n].running_mean.detach().double().clone(), mods[n].running_var.detach().double().clone()) for n in names}
        new, nb = _pooled_pass(net, make_batches(), names, prepare, guard)
        worst_rel, worst_mean, worst_name, low_var = 0.0, 0.0, None, 0
        for n in names:
            pm, pv = prev[n]
            nm, nv, _ = new[n]
            eps = mods[n].eps
            rel = ((nv - pv).abs() / (pv + eps))
            dm = (nm - pm).abs() / (pv + eps).sqrt()
            low_var += int((pv < eps).sum())
            if float(rel.max()) > worst_rel:
                worst_rel, worst_name = float(rel.max()), n
            worst_mean = max(worst_mean, float(dm.max()))
        with torch.no_grad():
            for n in names:
                nm, nv, _ = new[n]
                mods[n].running_mean.copy_(nm.to(mods[n].running_mean.dtype))
                mods[n].running_var.copy_(nv.to(mods[n].running_var.dtype))
                mods[n].num_batches_tracked.fill_(nb)
        info = {"pass": t, "n_batches": nb, "max_rel_var_diff": worst_rel, "max_rel_var_module": worst_name,
                "max_dmean_over_std": worst_mean, "channels_var_below_eps": low_var,
                "sec": time.perf_counter() - t0, "n_bn_updated": len(names)}
        passes.append(info)
        if log:
            log(f"lượt {t}: {nb} batch, max tương đối |Δvar|={worst_rel:.3e} ({worst_name}), "
                f"max |Δmean|/std={worst_mean:.3e}, kênh var<eps ở lượt trước: {low_var}, {info['sec']:.1f}s")
        if worst_rel < tol:
            converged = True
            break
    return passes, converged


@torch.no_grad()
def adapt_momentum(net, batches, prepare, guard=None, log=None, names=None):
    """Độ nhạy: reset thống kê của các BN thuộc đường forward, momentum=None, BN train mode, phần còn lại eval, một lượt."""
    net.eval()
    names = names if names is not None else forward_bn_names(net)
    mods = bn_modules(net)
    for n in names:
        mods[n].reset_running_stats()
        mods[n].momentum = None
        mods[n].train()
    t0 = time.perf_counter()
    nb = 0
    try:
        for x in batches:
            net(prepare(x))
            nb += 1
            if guard is not None:
                guard.check(nb)
    finally:
        for n in names:
            mods[n].eval()
            mods[n].momentum = 0.1  # trả về mặc định; không ảnh hưởng suy luận
    bad = [n for n in names if int(mods[n].num_batches_tracked) != nb]
    if bad:
        raise RuntimeError(f"BN không được cập nhật đủ {nb} batch: {bad[:5]}")
    info = {"n_batches": nb, "sec": time.perf_counter() - t0, "n_bn_updated": len(names)}
    if log:
        log(f"momentum=None: {nb} batch, {info['sec']:.1f}s")
    return [info], True


@torch.no_grad()
def adapt_momentum_pooled1(net, batches, prepare, guard=None, log=None, names=None, chunk=16):
    """B1 chính + độ nhạy trong CÙNG MỘT lượt (không thêm lượt).

    BN thuộc đường forward: reset, momentum=None, train mode (phần còn lại eval); forward_pre_hook chỉ QUAN SÁT
    đầu vào BN (không đổi hành vi, nên thống kê momentum bằng hệt adapt_momentum) và cộng dồn bằng float64, ổn định số
    (trừ giá trị tham chiếu theo kênh = trung bình của batch đầu tiên) tổng và tổng bình phương trên mọi điểm ảnh;
    mean gộp và phương sai gộp KHÔNG chệch (n-1). Trả về (thông tin, thống kê momentum [62 BN], thống kê pooled1
    [62 BN; 8 BN aux = checkpoint]). num_batches_tracked của BN được cập nhật = số batch của lượt."""
    import copy
    net.eval()
    names = names if names is not None else forward_bn_names(net)
    mods = bn_modules(net)
    for n in names:
        mods[n].reset_running_stats()
        mods[n].momentum = None
        mods[n].train()
    acc = {}

    def make_hook(n):
        def hook(mod, args):
            x = args[0]
            a = acc.get(n)
            if a is None:
                z = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device)
                a = acc[n] = {"s1": z.clone(), "s2": z.clone(), "ref": z.clone(), "n": 0, "calls": 0}
            first = a["calls"] == 0
            for c0 in range(0, x.shape[1], chunk):
                c1 = min(c0 + chunk, x.shape[1])
                d = x[:, c0:c1].double()
                if first:
                    a["ref"][c0:c1] = d.mean(dim=(0, 2, 3))
                d = d - a["ref"][c0:c1].view(1, -1, 1, 1)
                a["s1"][c0:c1] += d.sum(dim=(0, 2, 3))
                a["s2"][c0:c1] += (d * d).sum(dim=(0, 2, 3))
            a["n"] += x.shape[0] * x.shape[2] * x.shape[3]
            a["calls"] += 1
        return hook

    handles = [mods[n].register_forward_pre_hook(make_hook(n)) for n in names]
    t0 = time.perf_counter()
    nb = 0
    try:
        for x in batches:
            net(prepare(x))
            nb += 1
            if guard is not None:
                guard.check(nb)
    finally:
        for h in handles:
            h.remove()
        for n in names:
            mods[n].eval()
            mods[n].momentum = 0.1  # trả về mặc định; không ảnh hưởng suy luận
    bad = [n for n in names if int(mods[n].num_batches_tracked) != nb or acc.get(n, {"calls": -1})["calls"] != nb]
    if bad:
        raise RuntimeError(f"BN không được cập nhật/ghi nhận đủ {nb} batch: {bad[:5]}")
    mom = extract_bn_stats(net)
    pooled = copy.deepcopy(mom)
    for n in names:
        a = acc[n]
        m1 = a["s1"] / a["n"]
        var = ((a["s2"] / a["n"] - m1 * m1) * (a["n"] / (a["n"] - 1))).clamp_min(0.0)
        pooled[n]["running_mean"] = (a["ref"] + m1).float().cpu()
        pooled[n]["running_var"] = var.float().cpu()
    info = {"n_batches": nb, "sec": time.perf_counter() - t0, "n_bn_updated": len(names)}
    if log:
        log(f"momentum=None + pooled1 (cùng một lượt): {nb} batch, {info['sec']:.1f}s")
    return [info], mom, pooled


def group_of(name):
    return name.split(".")[0]


def compare_groups(pooled, mom, eps_by_name, groups=("detail", "segment", "bga", "head")):
    """S6 (chỉ báo cáo, không ngưỡng): theo nhóm, trung vị và lớn nhất của
    |var_pooled - var_mom| / (var_pooled + eps) và |mean_pooled - mean_mom| / sqrt(var_pooled + eps)."""
    out = {}
    for g in groups:
        vr, mr = [], []
        for n in pooled:
            if group_of(n) != g:
                continue
            vp, vm = pooled[n]["running_var"].double(), mom[n]["running_var"].double()
            mp, mm = pooled[n]["running_mean"].double(), mom[n]["running_mean"].double()
            e = eps_by_name[n]
            vr.append((vp - vm).abs() / (vp + e))
            mr.append((mp - mm).abs() / (vp + e).sqrt())
        if not vr:
            continue
        vr, mr = torch.cat(vr), torch.cat(mr)
        out[g] = {"n_channels": int(vr.numel()), "var_rel_median": float(vr.median()), "var_rel_max": float(vr.max()),
                  "mean_rel_median": float(mr.median()), "mean_rel_max": float(mr.max())}
    return out
