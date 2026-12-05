"""Loss cho method P (Person B): CE(main + aux) trên mỗi view + consistency loss giữa hai view.

Mã riêng của B; không sửa scripts/overfit_one_batch.py (dùng cùng công thức CE main+aux như ở đó,
tách thành hàm dùng lại được cho scripts/p1/train_p1_weather_consistency.py).
"""
import torch.nn.functional as F


def ce_main_plus_aux(outs, y, ignore_label, aux_weight):
    """outs: tuple logits của BiSeNetV2 ở aux_mode='train' (outs[0] = logits chính, outs[1:] = 4 đầu
    phụ). CE(ignore_index=ignore_label) cho mỗi đầu, đầu phụ nhân aux_weight. Giống
    scripts/overfit_one_batch.py:66-69 (đơn giản hoá, không phải OHEM của repo gốc)."""
    loss = F.cross_entropy(outs[0], y, ignore_index=ignore_label)
    for o in outs[1:]:
        loss = loss + aux_weight * F.cross_entropy(o, y, ignore_index=ignore_label)
    return loss


def consistency_loss(logits_a, logits_b, kind="mse"):
    """logits_a, logits_b: logits CHÍNH (không phải đầu aux) của hai view, cùng kích thước không gian
    (hai view dùng chung crop, xem src/data/p1/weather_consistency_dataset.py) -> không cần upsample.

    kind="mse" (mặc định, theo TASKS.md): MSE giữa softmax(a) và softmax(b).
    kind="kl": trung bình đối xứng KL(a||b) + KL(b||a), theo batchmean.
    """
    pa, pb = logits_a.softmax(dim=1), logits_b.softmax(dim=1)
    if kind == "mse":
        return F.mse_loss(pa, pb)
    if kind == "kl":
        kl_ab = F.kl_div(logits_a.log_softmax(dim=1), pb, reduction="batchmean")
        kl_ba = F.kl_div(logits_b.log_softmax(dim=1), pa, reduction="batchmean")
        return 0.5 * (kl_ab + kl_ba)
    raise ValueError(f"consistency kind không hỗ trợ: {kind}")


def uncertainty_weighted_consistency_loss(logits_a, logits_b, weight_map=None, kind="mse"):
    """Giống consistency_loss, nhưng nhân từng pixel với weight_map trước khi lấy trung bình -> vùng
    weight thấp (model không chắc / nhãn không đáng tin) đóng góp ít vào loss, tránh ép consistency ở
    nơi không nên ép.

    weight_map: tensor [N, H, W] trong [0, 1], cùng kích thước không gian với logits; None -> dùng
    proxy TỰ THÂN của model (max-softmax trên view a, detach — không lan gradient qua trọng số), vì
    ACDC có cung cấp mask uncertainty thật (_gt_invGray.png/_gt_invIds.png, xem data_lists/gt_trainval.txt)
    nhưng nhóm không giữ lại các file đó từ nguồn ACDC (chỉ có rgb_anon + gt/*_labelTrainIds.png), nên
    không dùng được mask thật; đây là phương án thay thế rẻ, không cần dữ liệu thêm (ghi rõ hạn chế
    trong báo cáo, không che giấu)."""
    if weight_map is None:
        weight_map = logits_a.detach().softmax(dim=1).amax(dim=1)
    pa, pb = logits_a.softmax(dim=1), logits_b.softmax(dim=1)
    w = weight_map.unsqueeze(1)
    if kind == "mse":
        return ((pa - pb) ** 2 * w).sum() / (w.sum() * pa.shape[1] + 1e-8)
    if kind == "kl":
        log_pa, log_pb = logits_a.log_softmax(dim=1), logits_b.log_softmax(dim=1)
        kl_ab = (pb * (log_pb - log_pa)).sum(dim=1)
        kl_ba = (pa * (log_pa - log_pb)).sum(dim=1)
        return 0.5 * ((kl_ab + kl_ba) * weight_map).sum() / (weight_map.sum() + 1e-8)
    raise ValueError(f"consistency kind không hỗ trợ: {kind}")
