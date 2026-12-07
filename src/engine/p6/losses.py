"""HyperUL — Hyperbolic Uncertainty Loss cho method P6 (Person B), phỏng theo Chen et al.,
"Hyperbolic Uncertainty Aware Semantic Segmentation" (IEEE T-ITS 2023, xem refer/nbnfioulu-202311303447.pdf),
test trực tiếp trên BiSeNetV2 + ACDC trong paper gốc.

ĐƠN GIẢN HOÁ QUAN TRỌNG (so với công thức gốc paper, đã verify bằng số — xem docs/P6_PLAN.md):
Paper tính uncertainty bằng khoảng cách hyperbolic d_c(x, 0) của embedding x = exp_0^c(v) (ánh xạ
exponential TẠI GỐC, Eq. 2) về lại gốc (Eq. 9). Với base point = gốc, đây là ĐẲNG THỨC TOÁN HỌC (không
phải xấp xỉ): d_c(exp_0^c(v), 0) = 2*||v|| với MỌI độ cong c > 0 (artanh là nghịch đảo đúng của tanh
trên toàn miền thực, không phụ thuộc c). Hệ quả: (1) tham số c KHÔNG ảnh hưởng uncertainty tương đối
(chỉ xuất hiện qua tỉ lệ d_x/d_max ở Eq. 10, c và hằng số 2 triệt tiêu hoàn toàn trong tỉ lệ) — khớp
quan sát thực nghiệm "mIoU ổn định với các giá trị c khác nhau" ở Bảng VIII của paper, ở đây là MỘT
ĐẲNG THỨC chứ không phải quan sát thực nghiệm, cho thiết kế base-point=gốc này; (2) tính trực tiếp
2*||v|| TRÁNH được lỗi tràn số thật: tanh(z) bão hoà CHÍNH XÁC về 1.0 trong float32 khi |z| > ~10, khiến
artanh(1.0) = inf (hoặc hằng số sai cố định nếu có clamp) — đã verify bằng số: với norm embedding thực
tế của logits CE (>10 là bình thường với pixel được phân loại tự tin), công thức tanh/artanh gốc cho
kết quả VÔ NGHĨA (hằng số sai không đổi ~8.32, không phụ thuộc giá trị thật) trong float32, trong khi
2*||v|| luôn hữu hạn và đúng. KHÔNG dùng c trong code (field `c` trong config chỉ để đối chiếu với
paper, xem configs/p6/train_p6_hyperul.yaml).

v = embedding dùng để tính uncertainty = logits của ĐẦU CHÍNH (outs[0], trước softmax, 19 chiều mỗi
pixel) — theo mô tả paper "embeddings of the last layer of trained SS models" (abstract + Fig. 2).
Đầu phụ (aux) KHÔNG áp HyperUL (xem docs/P6_PLAN.md quyết định thiết kế): vẫn CE thường nhân aux_weight,
giống mọi method P khác (ce_main_plus_aux của src/engine/p1/losses.py) — cô lập đúng MỘT thay đổi
(hàm loss của đầu chính) so với P5 (REVISED 2026-12-07: P6 = P5 + HyperUL, không phải P4a + HyperUL —
hàm loss trong module này KHÔNG đổi khi revise, chỉ đổi script/config dùng nó, xem docs/P6_PLAN.md).

Diễn giải Eq. 13 (OHUEM, "d_c^{hr} = d_c(x,0) + hr * (d_c(u,0) - d_c(x,0))"): bản PDF trích xuất mất
subscript rõ ràng; chúng tôi đọc "x" ở vế phải là pixel ÍT TỰ TIN NHẤT trong ảnh (so với "u" = tự tin
nhất), tức ngưỡng là phép nội suy TUYẾN TÍNH giữa d_min và d_max của ảnh theo h_r:
    threshold = d_min + h_r * (d_max - d_min)
Cách đọc này khớp MỌI mô tả bằng lời trong paper: h_r=1 -> threshold=d_max -> giữ MỌI pixel ("h_r=1
means that all pixel losses should be considered in the training stage" — đúng với mô tả gốc); h_r nhỏ
-> ngưỡng gần d_min -> chỉ giữ pixel uncertainty cao (distance nhỏ). Ghi rõ đây là suy luận của nhóm,
không phải trích dẫn chắc chắn 100% từ paper (không giấu).
"""
import torch
import torch.nn.functional as F


def hyperbolic_distance_from_origin(logits):
    """logits: [N, C, H, W] (đầu CHÍNH, trước softmax). Trả d_c(exp_0^c(v), 0) = 2*||v|| (xem docstring
    module), ||.|| là norm Euclidean theo chiều kênh (dim=1). Trả về [N, H, W]."""
    return 2.0 * torch.linalg.vector_norm(logits, dim=1)


def hyperul_main(logits, y, ignore_label, t, h_r, eps=1e-8):
    """HyperUL cho đầu CHÍNH (Eq. 11, 13, 14 của paper). t: hyperparameter uncertainty weight (mặc
    định paper = e ≈ 2.718). h_r: tỉ lệ OHUEM trong (0, 1] (mặc định khuyến nghị 1.0 = giữ mọi pixel,
    chỉ dùng soft-weight, KHÔNG prune cứng — xem docs/P6_PLAN.md về quyết định bắt đầu từ h_r=1.0 để cô
    lập đúng một biến thay đổi (uncertainty weighting) trước khi thử thêm OHUEM pruning).

    Tính riêng theo TỪNG ảnh trong batch (d_min/d_max/u là thống kê TRONG một ảnh, không gộp cả batch,
    đúng ý "most confidently classified pixel" của MỘT ảnh trong paper), rồi gộp loss bằng tổng/tổng số
    pixel được giữ trên CẢ batch (giống cách torch CE reduction='mean' gộp theo pixel, không phải theo
    ảnh, để không thiên vị ảnh có ít pixel được giữ)."""
    if t <= 0:
        raise ValueError(f"t phải > 0 (log(t+d) với d>=0): t={t}")
    if not (0.0 < h_r <= 1.0):
        raise ValueError(f"h_r phải trong (0, 1]: h_r={h_r}")
    n = logits.shape[0]
    d = hyperbolic_distance_from_origin(logits)  # [N, H, W]
    valid = y != ignore_label
    ce = F.cross_entropy(logits, y, ignore_index=ignore_label, reduction="none")  # [N, H, W], =0 ở pixel ignore

    total_loss = logits.new_zeros(())
    total_keep = 0
    for i in range(n):
        vmask = valid[i]
        if not bool(vmask.any()):
            continue
        d_valid = d[i][vmask]
        d_max = d_valid.max()
        d_min = d_valid.min()
        uw = 1.0 / torch.log(t + d[i] / (d_max + eps))  # Eq. 10 + 11
        thresh = d_min + h_r * (d_max - d_min)  # Eq. 13 (diễn giải, xem docstring module)
        keep = vmask & (d[i] <= thresh)
        total_loss = total_loss + (ce[i] * uw * keep).sum()
        total_keep = total_keep + int(keep.sum())
    if total_keep == 0:
        raise ValueError("HyperUL: không có pixel hợp lệ nào trong cả batch (mọi nhãn đều ignore_label)")
    return total_loss / total_keep


def hyperul_main_plus_aux(outs, y, ignore_label, aux_weight, t, h_r):
    """outs: tuple logits BiSeNetV2 aux_mode='train' (outs[0]=đầu chính, outs[1:]=4 đầu phụ). Đầu
    chính dùng HyperUL; đầu phụ vẫn CE thường nhân aux_weight (giống ce_main_plus_aux của
    src/engine/p1/losses.py) — cô lập đúng MỘT thay đổi so với P5 (chỉ loss đầu chính)."""
    loss = hyperul_main(outs[0], y, ignore_label, t, h_r)
    for o in outs[1:]:
        loss = loss + aux_weight * F.cross_entropy(o, y, ignore_index=ignore_label)
    return loss
