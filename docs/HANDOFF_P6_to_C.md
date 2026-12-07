# HANDOFF: P6 (Person B) -> C (ablation, báo cáo)

Cập nhật 2026-12-07: đã có số liệu thật, train xong 20 epoch. P6 là thí nghiệm train CUỐI CÙNG của dự
án (không có P7) — sau file này, tổng hợp B0→P6 để C viết báo cáo. Không sửa `docs/HANDOFF.md` (A),
`docs/HANDOFF_P_to_C.md` (P1/P2/P3), `docs/HANDOFF_P4_to_C.md` (P4a), hay `docs/HANDOFF_P5_to_C.md` (P5).

## 1. P6 là gì (tóm tắt, chi tiết xem `docs/P6_PLAN.md`)

**P6 = P5 + HyperUL** (Hyperbolic Uncertainty Loss, Chen et al., IEEE T-ITS, DOI
10.1109/TITS.2023.3312290). Mở rộng P5 (`scripts/p5/train_p5_semantic_unfreeze.py`) đúng MỘT điểm: thay
CE của đầu chính bằng HyperUL; đầu phụ vẫn CE thường. Mọi thứ khác GIỐNG HỆT P5-20 (KHÔNG PHẢI P5-40):
cùng `init_ckpt` (= P3a epoch10), cùng chiến lược đóng băng (Detail Branch đóng băng, Semantic Branch
hoàn toàn trainable, BN running stats đông cứng cả 2 nhánh backbone), cùng 2 param group optimizer
(`lr_semantic=1e-5`, `lr_head=1e-4`), cùng `epochs=20`, `batch_size=2`, `aux_weight=1.0`, `seed=42`.
Hyperparameter HyperUL: `t=2.718281828` (mặc định paper), `h_r=1.0` (KHÔNG bật OHUEM pruning, chỉ
soft-weight theo uncertainty).

(Thiết kế ban đầu của P6 là P4a + HyperUL, chưa train đầy đủ — đã revise sang P5 + HyperUL trước khi
chạy train chính thức, vì P5 đã thắng P4a trên mọi trục nên là nền so sánh đáng giá hơn. Xem
`docs/P6_PLAN.md` mục "REVISED".)

## 2. Bảng ablation theo checkpoint — SỐ LIỆU THẬT (2026-12-07, 1 seed=42, RTX 3050 Ti Laptop)

Nguồn train: `runs/train_p6_hyperul_20261207_192458/` (75 phút, 20 epoch, VRAM đỉnh 0,92/1,16 GiB).

| Checkpoint | ACDC tổng | fog | night | rain | snow | ACDC pixel_acc |
|---|---|---|---|---|---|---|
| epoch5 | 43,28 | — | — | — | — | 86,65 |
| epoch10 | 45,85 | — | — | — | — | 87,26 |
| epoch15 | 48,21 | — | — | — | — | 88,71 |
| **final/epoch20 (mIoU acdc_valid cao nhất, ĐƯỢC CHỌN)** | **49,13** | **48,93** | **28,52** | 54,94 | 49,28 | **89,11** |

mIoU tăng ĐƠN ĐIỆU theo epoch (43,28→45,85→48,21→49,13), giống P5 (cả 20 và 40 epoch) — checkpoint cuối
luôn tốt nhất. Chọn bằng `scripts/p4/select_best_stage2_checkpoint.py` (kết quả:
`runs/p6_selection.json`). Nguồn eval: `runs/eval_p1_acdc_valid_20261207_{204235,204535,204828,205114}
/metrics.json` (epoch5/10/15/final), `runs/eval_p1_cityscapes_20261207_205416/metrics.json` (final,
checkpoint được chọn).

**Cityscapes-val (forgetting) ở checkpoint final**: **61,16** mIoU, pixel_acc 92,17.

## 3. Bảng so sánh tổng — B0 → P6

| Method | ACDC tổng | fog | night | rain | snow | ACDC pixel_acc | **Cityscapes-val** |
|---|---|---|---|---|---|---|---|
| B0 | 25,35 | 25,42 | 11,18 | 32,74 | 25,08 | 60,50 | **74,60** |
| P4a (checkpoint chọn, epoch15) | 37,95 | 41,25 | 16,11 | 45,05 | 40,52 | 81,91 | 60,53 |
| P5-20 (checkpoint chọn, final) | 49,35 | 48,76 | 28,25 | 55,34 | 49,94 | 89,04 | 61,14 |
| P5-40 (final, tham chiếu — KHÔNG cùng epoch budget) | 51,36 | 51,60 | 31,54 | 57,27 | 50,69 | 89,61 | 58,97 |
| **P6 (checkpoint chọn, final, 20 epoch)** | **49,13** | **48,93** | **28,52** | 54,94 | 49,28 | **89,11** | **61,16** |

## 4. Đọc bảng — HyperUL (h_r=1.0, chỉ soft-weight) KHÔNG cho thấy cải thiện rõ rệt so với P5-20

**So sánh có kiểm soát chính (cùng 20 epoch, cùng mọi thứ khác): P6 vs P5-20.** KHÔNG dùng P5-40 để so
sánh trực tiếp vì training budget khác (sẽ nhầm "do loss" với "do train lâu hơn" — xem `docs/P6_PLAN.md`).

- **ACDC tổng: P6 49,13 so với P5-20 49,35 (−0,22 điểm)** — P6 THẤP HƠN một chút, nhưng chênh lệch này
  nằm trong biên độ nhiễu của 1 lần chạy/1 seed (so sánh với khoảng dao động per-condition ±0,3-0,7 điểm
  giữa các checkpoint liên tiếp của CÙNG method). KHÔNG đủ bằng chứng để nói HyperUL làm TỆ HƠN, cũng
  KHÔNG đủ để nói TỐT HƠN — kết quả thực chất là MỘT HOÀ (tie) trong giới hạn đo được.
- **Night (câu hỏi nghiên cứu trọng tâm): P6 28,52 so với P5-20 28,25 (+0,27 điểm)** — nhích lên nhẹ,
  nhưng quá nhỏ để coi là "cải thiện nighttime cụ thể" một cách có ý nghĩa (so với P5 cải thiện +12,14
  điểm so với P4a — ở quy mô hoàn toàn khác).
- **fog/snow/rain**: fog +0,17 (xấp xỉ), rain −0,40, snow −0,66 — không có xu hướng hệ thống, dao động
  cả 2 chiều, khớp giả thuyết "nhiễu 1-seed" hơn là "HyperUL ảnh hưởng có hướng tới một điều kiện cụ thể".
- **Cityscapes-val (forgetting): P6 61,16 so với P5-20 61,14 (+0,02)** — HOÀN TOÀN không đổi. HyperUL
  KHÔNG làm tăng hay giảm catastrophic forgetting so với P5-20 (cả hai đều không đánh đổi forgetting so
  với P4a 60,53).
- **Per-class IoU (19 lớp, P6 so với P5-20 ở checkpoint tốt nhất của mỗi method)**: chênh lệch lớn nhất
  là `person` (−2,42), `bicycle` (−1,99), `motorcycle` (−1,54), `wall` (+1,74) — KHÔNG có xu hướng
  "HyperUL giúp lớp khó/hiếm tốt hơn" như kỳ vọng từ cơ chế uncertainty-weighting của paper: các lớp
  hiếm (`bus` −0,51, `train` −0,94, `motorcycle` −1,54, `rider` +0,57) dao động cả 2 chiều, không nhất
  quán theo hướng cải thiện. Đây là một quan sát ÂM đáng ghi nhận: ở cấu hình `h_r=1.0` (không prune
  cứng, chỉ soft-weight), HyperUL không thể hiện được lợi ích lý thuyết của nó trên lớp khó/hiếm, ít
  nhất ở quy mô 1.198 ảnh train / 20 epoch / 1 seed của thí nghiệm này.
- **Chi phí train**: P6 chạy thật 20 epoch trong 4.501,6s (≈75 phút, ≈225s/epoch) — chậm hơn P5-20
  (ước lượng gốc ~137s/epoch, thực tế train dài của P5-40 cho thấy ~204-216s/epoch) một phần do vòng
  lặp Python per-ảnh trong `hyperul_main` (tính d_min/d_max riêng từng ảnh). VRAM đỉnh 0,92/1,16 GiB —
  xấp xỉ P5 (0,90/1,09 GiB), không đáng kể.

**Kết luận trung thực (không giấu kết quả âm, theo đúng CLAUDE.md)**: trong cấu hình đã thử (HyperUL,
`t=e`, `h_r=1.0`, trên nền P5 freeze/optimizer, 1 seed, 20 epoch), **HyperUL KHÔNG cho thấy cải thiện có
ý nghĩa** so với CE thường (P5-20) trên bất kỳ trục nào đã đo (ACDC tổng, night, per-class, forgetting).
Chênh lệch quan sát được nằm trong biên độ hợp lý của nhiễu 1-seed. Đây KHÔNG phải bằng chứng "HyperUL
không có ích nói chung" — chỉ là "ở cấu hình cụ thể này (h_r=1.0, không OHUEM, 1 seed, 20 epoch trên
1.198 ảnh) không đo được lợi ích rõ rệt" (xem Hạn chế, mục 6).

## 5. Trả lời câu hỏi nghiên cứu (P6, so với CLAUDE.md §8 áp dụng cho trục "hàm loss")

| Câu hỏi | Trả lời (dựa trên 1 seed, P6 vs P5-20) |
|---|---|
| HyperUL có cải thiện thêm segmentation trên nền P5 (đã mở Semantic Branch) không? | **KHÔNG rõ rệt** — chênh lệch −0,22 điểm ACDC tổng, trong biên độ nhiễu |
| Có cải thiện nighttime cụ thể không? | **KHÔNG đáng kể** — +0,27 điểm, quá nhỏ để kết luận |
| Có cải thiện lớp khó/hiếm (bus/train/motorcycle/rider/bicycle) không? | **KHÔNG** — dao động cả 2 chiều, không có xu hướng hệ thống |
| Có ảnh hưởng catastrophic forgetting (Cityscapes) không? | **KHÔNG** — 61,16 so với 61,14 của P5-20, không đổi |
| Cải thiện độ chính xác có đáng chi phí train thêm không? | **Không áp dụng được** — không có cải thiện đáng kể để đánh giá chi phí; chi phí thời gian cao hơn P5 (~225s/epoch so với ~137-216s/epoch) do vòng lặp per-ảnh của HyperUL |

## 6. Hạn chế cần ghi vào báo cáo (không giấu)

- **1 lần chạy / 1 seed (42)**, giống mọi method P khác — không có khoảng tin cậy. Với chênh lệch nhỏ
  như quan sát được ở đây (dưới 1 điểm mIoU hầu hết các trục), kết luận "không cải thiện" cũng CHỈ là
  quan sát từ 1 seed, không phải chứng minh thống kê "HyperUL vô dụng" — có thể seed khác cho kết quả
  khác đôi chút, nhưng xu hướng tổng thể (không có cải thiện hệ thống rõ rệt) là hợp lý để báo cáo.
- **`h_r=1.0` (không bật OHUEM pruning)** — chỉ thử nhánh "soft uncertainty weighting" của HyperUL,
  CHƯA thử nhánh "prune cứng pixel ít uncertain" (`h_r<1`, paper gợi ý {0.3, 0.5, 0.7, 0.9}). KHÔNG thể
  kết luận "HyperUL không có ích" một cách đầy đủ — chỉ kết luận được cho cấu hình `h_r=1.0` cụ thể này.
  Do P6 là thí nghiệm train cuối cùng của dự án (giới hạn thời gian/GPU), KHÔNG thử thêm `h_r<1`.
  Nên ghi rõ trong Limitation của báo cáo: "kết quả âm này chỉ áp dụng cho nhánh uncertainty-weighting
  của HyperUL, chưa kiểm tra nhánh OHUEM".
- **Diễn giải Eq. 13 (OHUEM)** là suy luận của nhóm từ mô tả bằng lời (bản PDF trích xuất mất subscript)
  — đã đối chiếu lại 2 lần (lúc thiết kế ban đầu và lúc revise sang nền P5), nhất quán với mọi mô tả
  bằng lời của paper, nhưng không phải trích dẫn ký hiệu 100% chắc chắn.
- **Tiêu chí chọn checkpoint** (mIoU acdc_valid cao nhất) đã "nhìn" acdc_valid trước khi chọn — không
  phải test set, nhưng không trung lập hoàn toàn (giống mọi method P khác).
- **Không so sánh trực tiếp P6 với P5-40** — training budget khác (20 vs 40 epoch), chênh lệch nếu có
  sẽ lẫn giữa "do loss" và "do train lâu hơn". P5-40 chỉ dùng làm tham chiếu bổ sung trong bảng mục 3.
- Chi phí train P6 (~225s/epoch thực tế) cao hơn P5 — do vòng lặp Python per-ảnh trong `hyperul_main`
  (tính riêng d_min/d_max từng ảnh trong batch) — có thể vectorize được nếu cần tối ưu thêm, nhưng
  không cần thiết cho dự án này (chi phí tuyệt đối vẫn nhỏ, 75 phút cho toàn bộ train).

## 7. Trạng thái dự án — B0 → P6 ĐÃ HOÀN TẤT

Đây là thí nghiệm train CUỐI CÙNG của dự án (theo quyết định của người dùng khi giao P6 — không có P7).
Tất cả method đã train + eval đầy đủ: B0 (baseline gốc), P4a (Stage 3 đóng băng toàn bộ backbone), P5-20
và P5-40 (Semantic Branch mở trainable), P6 (P5 + HyperUL). Bước tiếp theo: tổng hợp toàn bộ kết quả
(bảng mục 3 ở trên là bản tổng hợp đầy đủ nhất hiện có) để handoff cho C viết báo cáo — KHÔNG mở thêm
method/thí nghiệm mới.

Nguồn số liệu: `runs/train_p6_hyperul_20261207_192458/` (train, 4 checkpoint lưu),
`runs/eval_p1_acdc_valid_20261207_{204235,204535,204828,205114}/metrics.json` (acdc_valid, 4 checkpoint
theo thứ tự epoch5/10/15/final), `runs/eval_p1_cityscapes_20261207_205416/metrics.json` (cityscapes_val,
checkpoint final), `runs/p6_selection.json` (bảng chọn checkpoint).
