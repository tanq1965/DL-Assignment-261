# HANDOFF A → C: phần B0–B3 (vai trò A), gộp với số P của Trí

Cập nhật 2026-12-09. Nhánh `feat/a-train-b2b3`. Tài liệu nội bộ, tiếng Việt. Số thập phân dùng dấu chấm; số của Trí (gốc dùng dấu phẩy) đã đổi sang dấu chấm, giá trị giữ nguyên. Đơn vị mIoU là %.

## 1. Đọc gì ở đâu

| Cần | Đọc | Ở đâu |
|---|---|---|
| Chi tiết B0–B3: bảng theo điều kiện, IoU 19 lớp, chọn LR, thời gian huấn luyện, giới hạn | `docs/RESULTS_B2B3.md` | nhánh `feat/a-train-b2b3` |
| Chi tiết P (P1c … P6): recipe, bảng theo điều kiện, IoU 19 lớp trên test 406 | `docs/HANDOFF_FINAL_to_C.md` của Trí | `origin/feat/b-final-evaluation` (15c7b9d) |
| Tham số theo nhánh của P5/P6 | `docs/P5_PLAN.md:105`, `docs/P6_PLAN.md:140` | `origin/feat/b-p5-p6-semantic-branch-ablation` |
| Nguồn từng lượt chạy | thư mục `runs/<tên>_<ts>/metrics.json` | B: `../wt_final/runs` là worktree tạm trên máy A (Tân), không phải nơi lưu lâu dài; **bản lưu là `D:/DH/261/DL/results_test_A/` trên máy A** (C hỏi A nếu cần file gốc); P: `runs/` của Trí |

## 2. Bảng tổng hợp

Mọi ô là mIoU 19 lớp (%). B2/B3: mean ± std (ddof=1) qua 3 seed. P: một lần chạy (seed 42). "—" = không có số. `valid` = `acdc_valid` 402 ảnh (dùng chọn cấu hình); `test 406` = ACDC val chính thức 406 ảnh; Cityscapes val = 500 ảnh.

| Mô hình | Tham số train dùng khi suy luận (% của 2.457.763) | Tham số train kể cả aux | Dữ liệu train | Seed | valid 402 | test 406 | Cityscapes val |
|---|---|---|---|---|---|---|---|
| B0 (checkpoint gốc) | 0 | 0 | Cityscapes (checkpoint công khai), không train thêm | — | 25.35 | 24.71 (do Trí chạy) | 74.60 |
| B1 exact (AdaBN) | 0 | 0 | chỉ ước lượng thống kê BN từ 300 ảnh `acdc_train`, không nhãn | — (tất định) | 28.79 | 28.56 | 55.62 |
| B2 (BN affine) | 15.792 (0.64%) | 15.792 | `acdc_train` (1198 ảnh) | 0, 1, 2 | 49.01 ± 0.35 | 47.95 ± 0.10 | 64.76 ± 0.41 |
| B3 (decoder-only) | 300.307 (12.22%) | 300.307 | `acdc_train` (1198 ảnh) | 0, 1, 2 | 37.09 ± 0.41 | 35.95 ± 0.04 | 64.18 ± 0.46 |
| P1c (finetune thẳng, không aug) | 779.027 (31.70%) | 2.651.887 | `acdc_train` (có nhãn), không augmentation thời tiết | 42 | 35.65 | — | 53.17 |
| P1a (+RandomWeather) | 779.027 (31.70%) | 2.651.887 | `acdc_train` + weather giả lập (RandomWeather) | 42 | 36.43 | — | 55.01 |
| P1 (+RandomWeather + consistency) | 779.027 (31.70%) | 2.651.887 | `acdc_train` + weather giả lập + consistency MSE | 42 | 36.38 | — | 54.77 |
| P2a (+ConditionAwareWeather) | 779.027 (31.70%) | 2.651.887 | `acdc_train` + weather giả lập theo điều kiện | 42 | 36.84 | — | 58.32 |
| P2 (+ConditionAwareWeather + consistency) | 779.027 (31.70%) | 2.651.887 | `acdc_train` + weather giả lập theo điều kiện + consistency | 42 | 36.81 | — | 58.30 |
| P3a (Stage 2) | 779.027 (31.70%) | 2.651.887 | Cityscapes train + weather giả lập (RandomWeather), không dùng ACDC | 42 | 26.67 | — | — |
| P4a (Stage 3) | 779.027 (31.70%) | 2.651.887 | Cityscapes train (qua khởi tạo P3a epoch10) + ACDC train | 42 | 37.95 | 36.88 | 60.53 |
| P5-20 (mở Semantic Branch) | 1.938.531 (78.87%) | 3.811.391 | Cityscapes train (qua khởi tạo P3a epoch10) + ACDC train | 42 | 49.35 | 48.28 | 61.14 |
| P5-40 (40 epoch, tham chiếu) | 1.938.531 (78.87%) | 3.811.391 | như P5-20 | 42 | 51.36 | 50.35 | 58.97 |
| P6 (P5-20 + HyperUL) | 1.938.531 (78.87%) | 3.811.391 | như P5-20 | 42 | 49.13 | 48.51 | 61.16 |

Chú thích nguồn:
- B0: valid và Cityscapes `HANDOFF_FINAL_to_C.md:19`; test 406 **do Trí chạy** (`HANDOFF_FINAL_to_C.md:151`); A không chạy B0 trên test (`RESULTS_B2B3.md`). Giá trị valid và Cityscapes của B0 trùng `RESULTS_B2B3.md`.
- B1: valid, test 406, Cityscapes từ `RESULTS_B2B3.md:31`, `:74`, `:160`; Cityscapes của B1 không có trong tài liệu của Trí (`HANDOFF_FINAL_to_C.md:20` ghi "—"). Giá trị valid của B1 trùng `HANDOFF_FINAL_to_C.md:20`.
- B2: `RESULTS_B2B3.md:35` (valid), `:78` (test 406), `:164` (Cityscapes). B3: `:39`, `:82`, `:168`.
- P (valid và Cityscapes): `HANDOFF_FINAL_to_C.md` dòng 23 (P1c), 24 (P1a), 25 (P1), 26 (P2a), 27 (P2), 28 (P3a), 29 (P4a), 30 (P5-20), 31 (P5-40), 32 (P6). P4a, P5-20, P5-40, P6 trên test 406: dòng 152–155 (P4a, P5-20, P5-40, P6). P1c, P1a, P1, P2a, P2, P3a không có số trên test 406.
- Tập test của P chạy 2026-12-07 (`HANDOFF_FINAL_to_C.md:120`). Lưu ý tài liệu của Trí tự mâu thuẫn: mục 4 (dòng 88) viết "test CHƯA được chạy", mục 6 (dòng 120) viết "ĐÃ CHẠY, 2026-12-07"; tài liệu này theo mục 6.

Số tham số (tự tính, kiểm lại):
- Suy luận 2.457.763 (`build_model(19,"eval",256)`, `HANDOFF.md:90` của nhánh F); dựng ở `train` 4.330.623 (`HANDOFF.md:91`). 4.330.623 − 2.457.763 = 1.872.860 = tổng 4 đầu phụ aux2 37.475 + aux3 112.211 + aux4 374.291 + aux5_4 1.348.883 (`P5_PLAN.md:105`). Đầu phụ không chạy khi suy luận.
- B2: 15.792 (54 BN affine, `src/engine/finetune.py:4`); B3: 300.307 (head chính, `finetune.py:6`); cả hai đã đếm lại từ `best_params.pt`.
- P1c, P1a, P1, P2a, P2, P3a, P4a: train BGA 478.720 + head 300.307 = 779.027 khi suy luận; kể cả 4 aux = 2.651.887. Detail và segment đóng băng: `FROZEN_BRANCHES = ("detail","segment")` (`scripts/p1/train_p1_weather_consistency.py:43`), `freeze_backbone` được gọi ở `train_p1_weather_consistency.py:200`, `train_p1c_finetune_plain.py:165`, `train_p2_condition_aware.py:169`, `scripts/p3/train_p3_weather_consistency.py:208`, `scripts/p4/train_p4a_stage3_acdc_finetune.py:191`; con số 2.651.887 khớp nhóm tham số `bga_head_aux` ở `P5_PLAN.md:105`.
- P5-20, P5-40, P6: thêm Semantic Branch 1.159.504: 1.938.531 khi suy luận; kể cả aux 3.811.391 (`P5_PLAN.md:105`, `P6_PLAN.md:140`).

## 3. Test-clean 267

`testclean267` = 267/406 ảnh của ACDC val chính thức có recording không xuất hiện trong `acdc_train` cùng điều kiện (`splits/acdc_split_summary.md:21-29`). Chỉ có số của B1/B2/B3 (`RESULTS_B2B3.md:110`); **P không có số trên tập này, không so sánh B với P ở đây.**

| Mô hình | mIoU | fog | night | rain | snow | pixel_acc |
|---|---|---|---|---|---|---|
| B1 exact | 26.05 | 42.72 | 14.50 | 33.14 | 28.30 | 61.10 |
| B2 (mean ± std, 3 seed) | 45.23 ± 0.11 | 55.25 ± 1.35 | 33.05 ± 0.34 | 50.92 ± 0.21 | 52.58 ± 0.89 | 85.34 ± 0.18 |
| B3 (mean ± std, 3 seed) | 32.43 ± 0.09 | 43.71 ± 0.20 | 18.79 ± 0.19 | 40.64 ± 0.35 | 40.42 ± 0.86 | 77.59 ± 0.41 |

## 4. Cách đánh giá và parity

- B1/B2/B3 được đánh giá bằng `scripts/p1/eval_p1_weather_consistency.py` của nhánh F (15c7b9d, worktree `../wt_final` (trên máy A, Tân; C hỏi A nếu cần file gốc)), single-scale, không flip, độ phân giải gốc, batch 1, fp32; checkpoint xuất thành `full_state_dict.pt` (`scripts/export_full_state.py`). P và B0-test của Trí dùng cùng script này (`HANDOFF_FINAL_to_C.md:136-138`).
- Parity trên `acdc_valid`: 7 checkpoint (B1 exact, B2 ×3, B3 ×3) có chênh lệch mIoU bằng 0 so với mốc (`best_valid_miou` trong `final.json`; B1: số của `eval_model.py`), ngưỡng cho phép 0.001 (`RESULTS_B2B3.md`, mục Phương pháp).
- Tập test (`test406`, `testclean267`) của B chạy MỘT lần, 2026-12-09 16:59–17:20, không chạy lại lệnh nào (log `../test406_A_20261209_1659.log`, `../testclean267_A_20261209_1712.log` (trên máy A, Tân; C hỏi A nếu cần file gốc)). Tập test của P chạy 2026-12-07 (`HANDOFF_FINAL_to_C.md:120`).
- Dòng B0 của `valid` và Cityscapes trong `RESULTS_B2B3.md` đo bằng `scripts/eval_model.py`; B0 test 406 do Trí chạy bằng eval_p1 (`HANDOFF_FINAL_to_C.md:137-138`).

## 5. Khác biệt công thức B (B2/B3) và P

| Khía cạnh | B2/B3 (A) | P (Trí) | Nguồn |
|---|---|---|---|
| Seed | 0, 1, 2 (3 seed) | 42 (1 seed) | `RESULTS_B2B3.md`; `configs/base.yaml:2` (F); `HANDOFF_FINAL_to_C.md:15,82` |
| Dò LR | 4 mức LR qua hai lưới (1e-4, 1e-3 ở 16 epoch; 1e-3, 3e-3, 1e-2 ở 20 epoch), mỗi mức 3 seed, chọn trên valid | không dò; LR cố định (P1: 1e-4; P5/P6: Semantic Branch 1e-5, BGA/head/aux 1e-4) | `RESULTS_B2B3.md` (Giới hạn mục 2); `configs/p1/train_p1_weather_consistency.yaml`; `configs/p5/train_p5_semantic_unfreeze.yaml` |
| Crop train | 512x1024 | 384x768 | `configs/train_b2_e20.yaml`; `configs/base.yaml:12` (cả 4 nhánh của Trí) |
| Optimizer / scheduler | Adam, weight decay 0, LR giảm poly 0.9 về 0 theo từng bước | AdamW, weight decay 1e-4, **LR cố định, không scheduler** (các script p1, p3, p4, p5, p6 không có scheduler hay lệnh đặt lại LR) | `configs/train_b2_e20.yaml`; P: tạo optimizer ở `train_p1_weather_consistency.py:204-205`, `train_p1c_finetune_plain.py:169`, `train_p2_condition_aware.py:173`, `scripts/p3/train_p3_weather_consistency.py:212`, `train_p3c_finetune_plain.py:188`, `scripts/p4/train_p4a_stage3_acdc_finetune.py:195-196`, `scripts/p5/train_p5_semantic_unfreeze.py:288`, `scripts/p6/train_p6_hyperul.py:249` |
| Loss | cross-entropy trên logits chính, không dùng đầu phụ | CE logits chính + 4 đầu phụ (`aux_weight` 1.0); P1/P2/P3 thêm view weather và consistency | `configs/train_b2_e20.yaml`; yaml P1; `train_p1_weather_consistency.py:61-68` |
| Chế độ BN | B2: toàn mạng eval, chỉ affine của 54 BN được train. B3: backbone eval + no_grad; head train (BN running stats của head cập nhật, Dropout 0.1 bật) | BN của detail và segment ở eval (`freeze_backbone`), BN của BGA/head/aux ở train: running stats cập nhật, batch 2. P5/P6: BN của segment ở eval (running stats đông cứng), affine của segment vẫn train | `finetune.py:66-70,80-83`; P: `train_p1_weather_consistency.py:46-54`; P5/P6: `scripts/p5/train_p5_semantic_unfreeze.py:92-115` (`freeze_for_p5`, `re_freeze_bn`) |
| Khởi tạo | checkpoint gốc Cityscapes | P1c, P1a, P1, P2a, P2, P3a: checkpoint gốc; P4a, P5, P6: P3a epoch10 | `load_pretrained` ở `train_p1_weather_consistency.py:198`, `train_p1c_finetune_plain.py:163`, `scripts/p3/train_p3_weather_consistency.py:206`, `train_p4a_stage3_acdc_finetune.py:189`, `train_p5_semantic_unfreeze.py:276` |
| Dữ liệu train | `acdc_train` 1198 ảnh | P1c/P1a/P1/P2a/P2: `acdc_train` (+ weather giả lập); P3a: Cityscapes train + weather giả lập; P4a/P5/P6: Cityscapes train (qua khởi tạo P3a epoch10) + ACDC train | `scripts/p3/train_p3_weather_consistency.py:2-3,8-9`; `HANDOFF_FINAL_to_C.md:28-30` |
| Epoch | 20 (chọn LR cả ở 16 epoch) | 20 (P1 family, P5-20, P6); P5-40: 40 | `configs/train_b2_e20.yaml`; yaml P1; `HANDOFF_FINAL_to_C.md:31` |
| Mở Semantic Branch | không | P5, P6 | `HANDOFF_P5_to_C.md:10-13` |
| Tần suất chọn checkpoint | đánh giá `acdc_valid` ở epoch 4, 8, 12, 16, 20; lấy epoch tốt nhất | xem ba nhóm dưới bảng | `configs/train_b2_e20.yaml` (`eval_epochs`) |

Chọn checkpoint của P, ba nhóm:
- **P1c, P1a, P1, P2a, P2:** `HANDOFF_P_to_C.md:26-30` (nhánh `origin/feat/b-p3-p4-curriculum-learning`) chỉ liệt kê các thư mục run, không nói rõ chọn epoch nào; tiêu chí chung của Trí là mIoU `acdc_valid` cao nhất trong các checkpoint đã lưu (`HANDOFF_FINAL_to_C.md:13-14`; yaml P1 `save_every_epochs: 5`).
- **P3a, P4a:** tốt nhất trong các mốc đã lưu: P3a epoch10 (26.67 so với 22.51 ở epoch20) và P4a epoch15 (37.95 so với 36.76 ở epoch20); checkpoint cuối không phải tốt nhất ở cả hai giai đoạn (`HANDOFF_P4_to_C.md:52-54`, `HANDOFF_P5_to_C.md:24-25`, `HANDOFF_FINAL_to_C.md:114-115`).
- **P5, P6:** chọn theo mIoU valid cao nhất; kết quả trùng checkpoint cuối (epoch 20 với P5-20; mIoU tăng đơn điệu theo epoch), ghi ở `runs/p5_selection.json` và `runs/p6_selection.json` (`HANDOFF_FINAL_to_C.md:116,118`; `HANDOFF_P5_to_C.md:31-37`).
## 6. Chi phí

- Số tham số: mục 2. Kiến trúc suy luận của mọi mô hình trong bảng giống nhau (BiSeNetV2 không đầu phụ, `aux_mode='eval'`, 2.457.763 tham số; `HANDOFF.md:90-92`), nên chi phí suy luận giống nhau; FPS chưa đo riêng cho từng mô hình.
- Thời gian huấn luyện B2/B3 trên RTX 3050 Laptop (4 GiB), fp32, 20 epoch, 11.980 bước, batch 2, một lần gọi liên tục; gồm 5 lần đánh giá valid (`RESULTS_B2B3.md`, mục Thời gian huấn luyện và Ngân sách huấn luyện):

| Run | thời gian huấn luyện (s) | GPU |
|---|---|---|
| b2_lr3e-3_s0 | 2061.0 | NVIDIA GeForce RTX 3050 Laptop GPU |
| b2_lr3e-3_s1 | 1981.8 | NVIDIA GeForce RTX 3050 Laptop GPU |
| b2_lr3e-3_s2 | 2197.6 | NVIDIA GeForce RTX 3050 Laptop GPU |
| b3_lr1e-3_s0 | 1788.7 | NVIDIA GeForce RTX 3050 Laptop GPU |
| b3_lr1e-3_s1 | 1750.3 | NVIDIA GeForce RTX 3050 Laptop GPU |
| b3_lr1e-3_s2 | 1776.6 | NVIDIA GeForce RTX 3050 Laptop GPU |

- Khoảng thời gian 6 run: 1750.3 s đến 2197.6 s. T4 chưa đo.
- Trí ghi thời gian P5 ≈ 137 s/epoch và P4a ≈ 147.4 s/epoch khi chạy `--max-steps 30` (`HANDOFF_P5_to_C.md:55-56`); đây là số đo ngắn trên máy khác, không đặt cạnh số của B.
