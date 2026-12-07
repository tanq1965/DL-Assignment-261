# HANDOFF: P4a (Person B) -> C (ablation, báo cáo)

**Cập nhật 2026-12-07: đã có số liệu thật Stage 2 và Stage 3** (xem mục 3). Không sửa `docs/HANDOFF.md`
(A) hay `docs/HANDOFF_P_to_C.md` (P1/P2/P3).

**Quyết định đi kèm:** không chạy P3b (weather+consistency) và P3c (plain finetune) để tiết kiệm GPU —
sau khi thấy P3a (Stage 2) chỉ đạt 26,67 mIoU (gần B0, thua cả B1 AdaBN không-train), nhóm quyết định đi
thẳng sang P4a Stage 3 làm hướng chính thay vì mở rộng P3. P3a vẫn giữ lại làm input Stage 2 và làm điểm
đối chứng cho câu chuyện "chỉ augment synthetic weather trên domain nguồn là không đủ" trong phần
Method/Ablation.

## 1. P4a là gì (tóm tắt, chi tiết xem `docs/P4A_PLAN.md`)

Curriculum learning 3 giai đoạn: B0 → Stage 2 (fine-tune Cityscapes train + RandomWeather fog/night,
CE-only) → Stage 3 (tiếp tục fine-tune checkpoint Stage 2 trên ACDC train thật, CE-only, không
augmentation thêm). Mục tiêu: kiểm tra học thời tiết giả lập trước khi gặp thời tiết thật có giúp thích
nghi tốt hơn không.

## 2. Điểm QUAN TRỌNG cho bảng so sánh: Stage 2 = P3a, KHÔNG PHẢI một run riêng

**Stage 2 của P4a tái dùng đúng 1 run của `configs/p3/train_p3a_weather_noconsistency.yaml`** — quyết
định đã xác nhận với B để tiết kiệm GPU, vì công thức giống hệt nhau (Cityscapes train + RandomWeather
fog/night + CE-only, không consistency). Hệ quả cho báo cáo:

- Khi C có số liệu P3a (từ `docs/HANDOFF_P_to_C.md` hoặc chạy sau), **số đó CHÍNH LÀ số "P4a sau Stage
  2"** — không phải trùng hợp, là cùng 1 checkpoint. Đừng báo cáo như 2 kết quả độc lập; ghi rõ trong
  phần Method/Ablation là "P4a Stage 2 ≡ P3a".
- Chỉ **Stage 3** (checkpoint cuối, sau khi tiếp tục train trên ACDC train thật) là số liệu THẬT SỰ mới
  của P4a, cần thêm vào bảng.

## 3. Bảng ablation — SỐ LIỆU THẬT (2026-12-07, 1 seed=42, RTX 3050 Laptop)

mIoU (%), 19 lớp. Cột ACDC tổng/fog/night/rain/snow trên `acdc_valid` (402 ảnh); cột cuối trên
`cityscapes_val` (500 ảnh, đo forgetting).

| Method | ACDC tổng | fog | night | rain | snow | ACDC pixel_acc | **Cityscapes-val** |
|---|---|---|---|---|---|---|---|
| B0 | 25,35 | 25,42 | 11,18 | 32,74 | 25,08 | 60,50 | **74,60** |
| B1 AdaBN (exact / momentum) | 28,79 / 29,78 | | | | | | — |
| P1c / P1a / P1 | 35,65 / 36,43 / 36,38 | | | | | | 53,17 / 55,01 / 54,77 |
| P2a / P2 | 36,84 / 36,81 | | | | | | 58,32 / 58,30 |
| P3a = P4a Stage 2 (epoch10, checkpoint chọn cho Stage 3) | **26,67** | | | | | 70,45 | — (chưa eval) |
| P4a Stage 3, epoch5 | 34,69 | 38,05 | 14,98 | 42,82 | 36,50 | 79,58 | — (chưa eval) |
| P4a Stage 3, epoch10 | 36,07 | 39,69 | 18,49 | 42,20 | 38,07 | 82,77 | — (chưa eval) |
| **P4a Stage 3, epoch15 (checkpoint CUỐI CÙNG, đề xuất dùng cho báo cáo)** | **37,95** | **41,25** | 16,11 | **45,05** | **40,52** | 81,91 | **60,53** |
| P4a Stage 3, final/epoch20 | 36,76 | 39,46 | 17,91 | 43,21 | 38,23 | 83,01 | 55,88 |

**Đọc bảng:**
- **P4a epoch15 là method tốt nhất tới giờ trên cả 2 mặt**: ACDC cao nhất (37,95, vượt P2a — method tốt
  nhất trước đó), VÀ Cityscapes-val cao nhất trong mọi method đã fine-tune (60,53%, so với 53–58% của
  P1/P2) — ít bị catastrophic forgetting hơn hẳn, không phải đánh đổi như P1/P2.
- **mIoU không tăng đơn điệu theo epoch** ở cả Stage 2 (P3a: epoch10=26,67 tốt hơn epoch20=22,51 — train
  lâu hơn làm TỆ hơn) và Stage 3 (epoch15=37,95 > epoch20/final=36,76) — checkpoint cuối cùng KHÔNG phải
  checkpoint tốt nhất ở cả 2 giai đoạn. Phải chọn theo mIoU acdc_valid đo được, không giả định "train lâu
  hơn luôn tốt hơn".
- Giải thích cho hiệu ứng curriculum: Stage 2 (học weather giả lập trên Cityscapes sạch) tự nó chỉ nhích
  hơn B0 một chút (26,67 vs 25,35) và thua B1 AdaBN — augment synthetic weather trên domain nguồn,
  KHÔNG tiếp xúc domain đích, không đủ để thu hẹp domain gap. Nhưng dùng nó làm điểm khởi tạo cho Stage 3
  (fine-tune tiếp trên ACDC thật) cho kết quả tốt hơn fine-tune thẳng từ B0 (P1c: 35,65 → P4a epoch15:
  37,95) VÀ giữ Cityscapes tốt hơn — ủng hộ giả thuyết "làm quen trước, học thật sau" của P4a.
- Còn thiếu: eval `cityscapes_val` cho P3a và các checkpoint Stage 3 khác (epoch5/10/20) — không bắt buộc
  cho kết luận chính (đã có epoch15 = checkpoint được chọn), chỉ cần nếu muốn vẽ đường cong đầy đủ.

Nguồn số liệu: `runs/eval_p1_acdc_valid_20261207_0945{13,16,18}/metrics.json`,
`runs/eval_p1_acdc_valid_20261207_095018/metrics.json` (Stage 3, 4 checkpoint),
`runs/eval_p1_cityscapes_20261207_095851/metrics.json` (Stage 3 epoch15),
`runs/eval_p1_cityscapes_20261207_095235/metrics.json` (Stage 3 final). Checkpoint train:
`runs/train_p3a_weather_noconsistency_20261206_201633/` (Stage 2),
`runs/train_p4a_stage3_acdc_finetune_20261207_085832/` (Stage 3). Cùng định dạng `metrics.json` như mọi
method P khác (đọc bằng `scripts/p1/eval_p1_weather_consistency.py`, checkpoint-agnostic), nên công cụ
của C (`scripts/analyze_findings.py`, `scripts/analyze_confusion.py`) dùng được không cần sửa.

## 4. Việc đã xong / còn thiếu

| Việc | Ai | Trạng thái |
|---|---|---|
| Chạy Stage 2 thật (= P3a) | B | **xong** 2026-12-06 (`runs/train_p3a_weather_noconsistency_20261206_201633/`, 20 epoch) |
| Chọn checkpoint Stage 2 tốt nhất | B | **xong** — epoch10 (26,67 mIoU acdc_valid), dùng làm `init_ckpt` Stage 3 |
| Chạy Stage 3 thật | B | **xong** 2026-12-07 (`runs/train_p4a_stage3_acdc_finetune_20261207_085832/`, 20 epoch, 147,4s/epoch, VRAM đỉnh ~0,95 GiB) |
| Eval Stage 2 + Stage 3 trên acdc_valid | B | **xong** — xem bảng mục 3 |
| Eval Stage 3 (epoch15, checkpoint chọn) trên cityscapes_val | B | **xong** — 60,53 mIoU |
| Eval P3a + Stage 3 (epoch5/10/20) trên cityscapes_val | — | chưa chạy — không bắt buộc, chỉ cần nếu C muốn vẽ đường cong đầy đủ |
| P3b / P3c | — | **quyết định không chạy** (xem đầu file) — không phải "chưa làm", là chủ động bỏ |

## 5. Hạn chế cần ghi vào báo cáo (không giấu)

- **Tiêu chí chọn checkpoint** (mIoU acdc_valid cao nhất trong số các checkpoint lưu theo epoch) là một
  lựa chọn thiết kế của curriculum learning, không phải tiêu chí trung lập — áp dụng ở CẢ Stage 2 (chọn
  epoch10) và Stage 3 (chọn epoch15): checkpoint được chọn đã "nhìn" acdc_valid trước khi dùng (không phải
  test set, nhưng cần nói rõ trong Method/Limitation để không bị hiểu là "mù" với ACDC).
- mIoU không tăng đơn điệu theo epoch ở cả 2 giai đoạn (xem mục 3) — nếu không eval tất cả checkpoint đã
  lưu mà chỉ lấy checkpoint cuối, sẽ báo cáo sai kết quả tốt nhất của method.
- Mọi số là 1 lần chạy / 1 seed (42), giống mọi method khác — chưa có khoảng tin cậy; P3a/P4a chỉ chạy 1
  lần nên không biết phần biến động epoch-to-epoch là do overfit thật hay nhiễu.
- P3b/P3c (consistency loss, finetune Cityscapes thường) không có số liệu — không thể so sánh trực tiếp
  "consistency loss có giúp P3 không" như đã làm được cho P1 vs P1a hay P2 vs P2a; nêu rõ đây là giới hạn
  về thời gian/compute, không phải P3b/c bị loại vì kết quả xấu.
