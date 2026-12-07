# HANDOFF: P5 (Person B) -> C (ablation, báo cáo)

Cập nhật 2026-12-07 (lần 2): đã train thêm tới 40 epoch (gấp đôi lần chạy 20 epoch ban đầu) và eval đủ
cả 8 checkpoint (epoch5/10/.../35/final) trên acdc_valid + cityscapes_val cho checkpoint final. Số liệu
20-epoch ban đầu GIỮ NGUYÊN bên dưới (không xoá) — mục 2b/3b là dữ liệu MỚI, đọc sau mục 2/3 gốc. Không
sửa `docs/HANDOFF.md` (A), `docs/HANDOFF_P_to_C.md` (P1/P2/P3), hay `docs/HANDOFF_P4_to_C.md` (P4a).

## 1. P5 là gì (tóm tắt, chi tiết xem `docs/P5_PLAN.md`)

Mở rộng P4a Stage 3 đúng MỘT điểm: Semantic Branch (`model.segment`) HOÀN TOÀN trainable thay vì đóng
băng (Detail Branch vẫn đóng băng, BN running stats vẫn đông cứng ở CẢ HAI nhánh backbone). Cùng
`init_ckpt` (= P3a epoch10), cùng dữ liệu/batch_size/epochs/aux_weight/seed như P4a — khác đúng chiến
lược đóng băng + learning rate (2 param group: `semantic` lr=1e-5, `bga_head_aux` lr=1e-4).

## 2. Bảng ablation — SỐ LIỆU THẬT (2026-12-07, 1 seed=42, RTX 3050 Ti Laptop)

mIoU (%), 19 lớp. Cột ACDC tổng/fog/night/rain/snow trên `acdc_valid` (402 ảnh); cột cuối trên
`cityscapes_val` (500 ảnh, đo forgetting). Số B0/P2a/P4a lấy từ `docs/HANDOFF_P4_to_C.md` §3 (không đổi).

| Method | ACDC tổng | fog | night | rain | snow | ACDC pixel_acc | **Cityscapes-val** |
|---|---|---|---|---|---|---|---|
| B0 | 25,35 | 25,42 | 11,18 | 32,74 | 25,08 | 60,50 | **74,60** |
| P2a | 36,84 | | | | | | 58,32 |
| P4a Stage 3, epoch15 (checkpoint P4a chọn) | 37,95 | 41,25 | 16,11 | 45,05 | 40,52 | 81,91 | 60,53 |
| P4a Stage 3, final/epoch20 | 36,76 | 39,46 | 17,91 | 43,21 | 38,23 | 83,01 | 55,88 |
| P5, epoch5 | 42,15 | 42,69 | 21,32 | 50,88 | 44,11 | 85,21 | — (chưa eval) |
| P5, epoch10 | 46,33 | 44,94 | 27,65 | 54,09 | 45,59 | 87,52 | — (chưa eval) |
| P5, epoch15 | 47,98 | 48,14 | 26,69 | 56,45 | 48,31 | 88,27 | — (chưa eval) |
| **P5, final/epoch20 (checkpoint CUỐI CÙNG, được chọn)** | **49,35** | **48,76** | **28,25** | 55,34 | **49,94** | **89,04** | **61,14** |

**Tiêu chí chọn checkpoint P5**: mIoU acdc_valid cao nhất (giống P4a) —
`scripts/p4/select_best_stage2_checkpoint.py --glob "runs/eval_p1_acdc_valid_20261207_1357{26},_1359{05},_1400{41},_1402{17}/metrics.json"`
(chi tiết: `runs/p5_selection.json`). KHÁC P4a: checkpoint tốt nhất của P5 chính là checkpoint CUỐI CÙNG
(epoch20) — mIoU tăng ĐƠN ĐIỆU theo epoch (42,15 -> 46,33 -> 47,98 -> 49,35), không có hiện tượng
"train lâu hơn làm tệ hơn" như P3a/P4a. Vẫn ghi `ts` eval cụ thể để C đối chiếu nếu cần:
`runs/eval_p1_acdc_valid_20261207_{135726,135905,140041,140217}/metrics.json` (theo thứ tự
epoch5/10/15/final), `runs/eval_p1_cityscapes_20261207_140417/metrics.json` (final, checkpoint được
chọn).

## 3. Đọc bảng — P5 THẮNG P4a trên MỌI trục đo được

- **P5 vượt P4a (checkpoint tốt nhất của mỗi method) trên TẤT CẢ các chỉ số**: ACDC tổng 49,35 so với
  37,95 (**+11,40 điểm, +30% tương đối**); night 28,25 so với 16,11 (**+12,14 điểm, +75% tương đối** —
  cải thiện tương đối LỚN NHẤT trong 4 điều kiện, đúng với câu hỏi nghiên cứu "có cải thiện night cụ thể
  không"); fog/rain/snow đều tăng rõ rệt.
- **KHÔNG đánh đổi catastrophic forgetting** — ngược lại: Cityscapes-val của P5 (61,14) còn CAO HƠN
  P4a (60,53), dù Semantic Branch (chứa phần lớn tham số semantic/context của backbone) được mở
  trainable và chỉ train trên ACDC (1.198 ảnh thật). Đây là kết quả BẤT NGỜ tích cực: thường mở thêm
  tham số cho fine-tune domain đích sẽ làm tệ hơn domain nguồn (trade-off kinh điển), nhưng ở đây cả
  hai domain đều cải thiện so với P4a.
- **mIoU tăng ĐƠN ĐIỆU theo epoch** (khác P3a/P4a, nơi checkpoint giữa tốt hơn checkpoint cuối) — gợi ý
  mô hình CHƯA overfit lên ACDC train ở epoch 20; có thể train thêm epoch sẽ còn cải thiện, nhưng theo
  đúng quy ước "chỉ 1 lần train đầy đủ" của dự án (giới hạn GPU/deadline), KHÔNG chạy thêm epoch cho lần
  này — nêu rõ đây là hướng mở (future work), không phải giới hạn đã khắc phục.
- **Chi phí train gần như không đổi**: P5 ~137s/epoch (đo lúc `--max-steps 30`) so với P4a ~147,4s/epoch
  — P5 KHÔNG chậm hơn dù backprop qua nhiều tham số hơn (Semantic Branch của BiSeNetV2 nhẹ: kênh nhỏ
  16->128, giảm không gian nhanh); VRAM đỉnh tương đương (~1,09 GiB P5 so với ~0,95 GiB P4a, theo
  `docs/P5_PLAN.md`), cả hai đều rất xa ngưỡng guard 3,6 GiB. Kết luận: cải thiện độ chính xác lớn, chi
  phí thêm KHÔNG đáng kể — "worth it" rõ ràng (câu hỏi nghiên cứu #4, CLAUDE.md §8).

## 2b. Train thêm tới 40 epoch — SỐ LIỆU THẬT (2026-12-07, cùng seed=42, cùng init_ckpt/data/batch_size)

Chạy mới hoàn toàn (không resume) với `epochs: 40` (giữ nguyên mọi tham số khác —
`configs/p5/train_p5_semantic_unfreeze.yaml`, xem comment dòng 36). Nguồn:
`runs/train_p5_semantic_unfreeze_20261207_142148/`.

| Checkpoint | ACDC tổng | fog | night | rain | snow | ACDC pixel_acc |
|---|---|---|---|---|---|---|
| epoch5 | 42,44 | 43,11 | 21,61 | 51,06 | 44,28 | 85,39 |
| epoch10 | 46,32 | 45,02 | 27,65 | 54,15 | 45,64 | 87,57 |
| epoch15 | 48,02 | 48,39 | 26,86 | 56,36 | 48,15 | 88,34 |
| epoch20 | 49,32 | 48,87 | 28,20 | 55,31 | 49,74 | 89,05 |
| epoch25 | 49,64 | 48,05 | 28,17 | 58,11 | 50,86 | 88,31 |
| epoch30 | 48,92 | 48,10 | 26,07 | 58,10 | 51,70 | 86,14 |
| epoch35 | 50,73 | 48,55 | 30,15 | 57,63 | 51,43 | 89,49 |
| **final/epoch40 (mIoU acdc_valid cao nhất)** | **51,36** | **51,60** | **31,54** | 57,27 | 50,69 | **89,61** |

**Cityscapes-val (forgetting) ở checkpoint final/epoch40**: **58,97** mIoU, pixel_acc 92,34
(`runs/eval_p1_cityscapes_20261207_190253/metrics.json`).

Nguồn eval acdc_valid (theo thứ tự epoch5→final):
`runs/eval_p1_acdc_valid_20261207_{184225,184535,184838,185108,185402,185633,185900,190053}/metrics.json`.

## 3b. Đọc số liệu 40-epoch — ACDC tiếp tục tăng, nhưng forgetting QUAY LẠI (khác kết luận ở mục 3)

- **mIoU acdc_valid KHÔNG đơn điệu tuyệt đối tới epoch 40** (có một chỗ lõm ở epoch30: 48,92 < epoch25
  49,64) nhưng xu hướng chung vẫn TĂNG, và epoch40 (51,36) là điểm cao nhất toàn bộ — vượt epoch20
  (49,32, xấp xỉ bản 20-epoch gốc 49,35) thêm **+2,01 điểm**. Vậy câu hỏi mở ở mục 5 gốc ("train thêm có
  tiếp tục cải thiện không") nay có câu trả lời: CÓ, nhưng không hoàn toàn đơn điệu như 20 epoch đầu.
- **Night cải thiện thêm**: 31,54 so với 28,25 (bản 20-epoch) — vẫn là điều kiện yếu nhất tuyệt đối
  nhưng khoảng cách với fog/rain/snow đã hẹp hơn một chút.
- **NHƯNG forgetting trên Cityscapes-val quay lại rõ**: 58,97 so với 61,14 (bản 20-epoch) — **giảm
  2,17 điểm**, và cũng THẤP HƠN P4a (60,53). Kết luận "KHÔNG đánh đổi forgetting" ở mục 3 (dòng 44-48)
  CHỈ ĐÚNG ở mốc 20 epoch — train tiếp tới 40 epoch làm lộ lại trade-off kinh điển (domain đích càng tốt,
  domain nguồn càng tệ) mà bản 20-epoch tưởng như đã tránh được.
- **Kết luận thực dụng cho báo cáo**: đây là một ablation có giá trị — "số epoch train trên target
  domain" là một điểm vận hành (operating point) có trade-off rõ ràng giữa ACDC mIoU và Cityscapes
  mIoU, không phải "epoch nhiều hơn luôn tốt hơn". Nên trình bày CẢ HAI mốc (20 và 40 epoch) trong báo
  cáo làm ablation theo epoch, thay vì chỉ chọn một con số "tốt nhất" duy nhất.
- **Quyết định checkpoint nào là "P5 chính thức" của dự án cần người quyết (không tự động chọn ở đây)**:
  nếu tiêu chí là mIoU acdc_valid cao nhất tuyệt đối (giống P4a) thì epoch40/final (51,36) thắng; nếu ưu
  tiên không đánh đổi forgetting (giữ vị trí của P5 là "cải thiện cả hai domain so với P4a") thì
  epoch20/final (49,35, Cityscapes 61,14) vẫn là lựa chọn an toàn hơn. `runs/p5_selection.json` CHƯA
  được cập nhật để phản ánh lần chạy 40-epoch này — chờ quyết định.

## 4. Trả lời 4 câu hỏi nghiên cứu (CLAUDE.md §8)

| Câu hỏi | Trả lời (dựa trên 1 seed, xem giới hạn ở mục 5) |
|---|---|
| Semantic Branch unfreezing có cải thiện target-domain segmentation không? | **CÓ**, rõ rệt (+11,40 điểm ACDC mIoU so với P4a) |
| Có cải thiện nighttime cụ thể không? | **CÓ**, cải thiện tương đối LỚN NHẤT trong 4 điều kiện (+75% so với P4a, dù vẫn là điều kiện yếu nhất tuyệt đối trong cả 2 method) |
| Có tăng catastrophic forgetting trên Cityscapes không? | **KHÔNG** — Cityscapes-val còn tăng nhẹ (+0,61 so với P4a) |
| Cải thiện độ chính xác có đáng chi phí train thêm không? | **CÓ, rất đáng** — chi phí thời gian/VRAM gần như không đổi so với P4a |

## 5. Hạn chế cần ghi vào báo cáo (không giấu — giống P4a)

- **1 lần chạy / 1 seed (42)**, giống mọi method P khác — không có khoảng tin cậy; kết quả "P5 thắng
  P4a trên mọi trục" là MỘT quan sát từ 1 seed, không phải kết luận thống kê chắc chắn. Khuyến nghị nêu
  rõ trong Limitation: cần nhiều seed để xác nhận độ ổn định của kết luận này.
- **Tiêu chí chọn checkpoint** (mIoU acdc_valid cao nhất) đã "nhìn" acdc_valid trước khi chọn — không
  phải test set, nhưng không trung lập hoàn toàn (giống P4a).
- mIoU tăng đơn điệu tới epoch 20 — CHƯA biết liệu train thêm (epoch 25, 30...) có tiếp tục cải thiện
  hay bắt đầu giảm (như P3a/P4a) vì KHÔNG train thêm (giới hạn 1 lần train đầy đủ/method). Đây là giới
  hạn phạm vi thử nghiệm, không phải bằng chứng "20 epoch là tối ưu".
- Night vẫn là điều kiện yếu nhất tuyệt đối (28,25 so với fog 48,76/rain 55,34/snow 49,94) dù cải thiện
  tương đối lớn nhất — không nên diễn giải quá mức thành "đã giải quyết vấn đề night", chỉ là "cải thiện
  đáng kể so với baseline đóng băng toàn bộ backbone".

Nguồn số liệu: `runs/train_p5_semantic_unfreeze_20261207_125017/` (train, 4 checkpoint lưu),
`runs/eval_p1_acdc_valid_20261207_{135726,135905,140041,140217}/metrics.json` (acdc_valid, 4
checkpoint theo thứ tự epoch5/10/15/final), `runs/eval_p1_cityscapes_20261207_140417/metrics.json`
(cityscapes_val, checkpoint final), `runs/p5_selection.json` (bảng chọn checkpoint). Cùng định dạng
`metrics.json` như mọi method P khác (đọc bằng `scripts/p1/eval_p1_weather_consistency.py`,
checkpoint-agnostic), công cụ của C dùng được không cần sửa.
