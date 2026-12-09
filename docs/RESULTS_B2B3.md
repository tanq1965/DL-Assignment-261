# Kết quả B1/B2/B3 trên ACDC và Cityscapes (vai trò A)

Bảng bên dưới do `scripts/summarize_b1b2b3.py` sinh ra từ các file `metrics.json` và `final.json`; mọi con số là số đọc từ file (đơn vị %, 2 chữ số thập phân), mỗi dòng ghi đường dẫn nguồn. Không có số nào của phương pháp P trong file này.

## Phương pháp

| Mô hình | Cách thích nghi | Tham số train | Nguồn |
|---|---|---|---|
| B1 (AdaBN exact) | Thay thống kê BN của 54 BN trên đường forward bằng thống kê gộp chính xác theo từng tầng, tính trên tập con mỗi ảnh thứ 4 của `acdc_train` (300 ảnh, không nhãn). BN của đầu phụ giữ giá trị của checkpoint. | 0 | `configs/adapt_bn_exact.yaml`; `runs/bn_stats/b1_adabn_exact/bn_stats.pt` (sha256 `7afc822825dcc1bad35da575df97fb27a1e5804283f123531e55b1d3968bfa58`) |
| B2 (BN affine) | Train weight và bias của 54 BN trên đường forward; BN dùng thống kê của checkpoint, Dropout tắt. | 15.792 (108 tensor) | `src/engine/finetune.py:4`; `tests/test_train_head.py:167`; đếm lại từ `best_params.pt` của `b2_lr3e-3_s0` cho 15.792 |
| B3 (decoder-only) | Train SegmentHead chính (`head.*`). Backbone (detail, segment, bga) ở eval và chạy dưới `no_grad`; head ở chế độ train: BN running stats của head cập nhật, Dropout 0,1 của head bật. | 300.307 (5 tensor) | `src/engine/finetune.py:6`, `:66-70` (`set_modes`: `net.eval()` rồi `net.head.train()`), `:80-83` (`no_grad` cho detail/segment/bga); `src/models/bisenetv2.py:19` (BN trong ConvBNReLU), `:290` (`nn.Dropout(0.1)` của SegmentHead); `tests/test_train_head.py:167`; đếm lại từ `best_params.pt` của `b3_lr1e-3_s0` cho 300.307 |

- Huấn luyện B2/B3: dữ liệu `acdc_train` (1198 ảnh), Adam, weight decay 0, LR giảm poly 0,9 về 0 theo từng bước, loss cross-entropy ignore 255 trên logits chính, batch 2, crop 512x1024, fp32, 20 epoch (`configs/train_b2_e20.yaml`, `configs/train_b3_e20.yaml`).
- Checkpoint tốt nhất chọn theo mIoU `acdc_valid` (402 ảnh) tại epoch 4, 8, 12, 16, 20. Ba seed 0, 1, 2 cho mỗi phương pháp, cùng một loại GPU.
- LR chọn trên `acdc_valid` theo luật của `scripts/run_grid.py`: mean `best_valid_miou` qua 3 seed theo từng LR; LR kém mức cao nhất không quá 0,001 (0,10 điểm %) coi là hoà và chọn LR nhỏ nhất. Không gian LR: {1e-4 (16 epoch), 1e-3 (16 và 20 epoch), 3e-3, 1e-2 (20 epoch)}. Kết quả: B2 chọn 3e-3, B3 chọn 1e-3 (mục "Chọn LR").
- Đánh giá: `scripts/p1/eval_p1_weather_consistency.py` của nhánh `origin/feat/b-final-evaluation` (commit 15c7b9d, worktree `../wt_final`), single-scale, không flip, độ phân giải gốc, batch 1, fp32. Checkpoint B2/B3/B1 được xuất thành `full_state_dict.pt` (`scripts/export_full_state.py`); mIoU `acdc_valid` của bản xuất trùng mốc (`best_valid_miou` trong `final.json`; B1: 0.287892426013666) với chênh lệch 0 ở cả 7 mô hình (pha 1, ngưỡng cho phép 0,001).
- Bốn tập đánh giá: `valid` (402 ảnh, tách từ ACDC train), `test406` (ACDC val chính thức), `testclean267` (`splits/acdc_test_clean.txt`), `cityscapes` (Cityscapes val, 500 ảnh; chỉ để đo giữ chất lượng điều kiện bình thường, không dùng chọn cấu hình).
- `testclean267` = 267 trong 406 ảnh của ACDC val chính thức có recording không xuất hiện trong `acdc_train` (cùng điều kiện); định nghĩa và bảng recording ở `splits/acdc_split_summary.md:21-29`.
- Tập test (`test406`, `testclean267`) chạy MỘT lần, 2026-12-09 16:59–17:20, không chạy lại lệnh nào. Log: `../test406_A_20261209_1659.log` và `../testclean267_A_20261209_1712.log` (ngoài repo, cạnh thư mục dự án).
- Dòng B0 (checkpoint gốc `model_final_v2_city.pth`, không thích nghi) ở bảng `valid` và `cityscapes` đọc từ `runs/eval_b0_acdc_valid_20261128_134751/metrics.json` và `runs/eval_b0_cityscapes_20261128_134931/metrics.json`. Pipeline của B0 là `scripts/eval_model.py`, còn B1/B2/B3 chạy bằng eval_p1; hai pipeline tương đương theo parity pha 1 (B1: eval_p1 trùng số của `eval_model.py`; B2/B3: trùng `best_valid_miou` của `train_head`; chênh lệch 0 ở cả 7 mô hình). B0 chưa chạy lại bằng eval_p1. Ở `test406` và `testclean267` dòng B0 là "—": A không chạy B0 trên test.

## Kết quả B1/B2/B3 theo tập

### ACDC valid (tách từ ACDC train; dùng chọn LR và checkpoint); 402 ảnh

Đơn vị %. Dòng "trung bình" = mean ± std (ddof=1) của các dòng seed liền trên.

| Mô hình | mIoU | fog | night | rain | snow | pixel_acc | Nguồn (metrics.json) |
|---|---|---|---|---|---|---|---|
| b0_original | 25.35 | 25.42 | 11.18 | 32.74 | 25.08 | 60.50 | D:/DH/261/DL/DL-Assignment-261/runs/eval_b0_acdc_valid_20261128_134751/metrics.json |
| b1_adabn_exact | 28.79 | 26.89 | 14.12 | 36.89 | 28.40 | 63.94 | D:/DH/261/DL/wt_final/runs/valid_b1_adabn_exact_20261209_163552/metrics.json |
| b2_lr3e-3_s0 | 48.62 | 48.23 | 28.81 | 55.76 | 51.06 | 89.02 | D:/DH/261/DL/wt_final/runs/valid_b2_lr3e-3_s0_20261209_163802/metrics.json |
| b2_lr3e-3_s1 | 49.28 | 48.08 | 29.58 | 56.92 | 50.34 | 89.28 | D:/DH/261/DL/wt_final/runs/valid_b2_lr3e-3_s1_20261209_164009/metrics.json |
| b2_lr3e-3_s2 | 49.12 | 47.89 | 29.21 | 57.30 | 51.20 | 88.81 | D:/DH/261/DL/wt_final/runs/valid_b2_lr3e-3_s2_20261209_164213/metrics.json |
| **B2 (BN affine) trung bình** | 49.01 ± 0.35 | 48.07 ± 0.17 | 29.20 ± 0.38 | 56.66 ± 0.80 | 50.87 ± 0.46 | 89.03 ± 0.24 | trung bình của 3 dòng trên |
| b3_lr1e-3_s0 | 36.63 | 39.47 | 17.07 | 43.88 | 39.01 | 82.29 | D:/DH/261/DL/wt_final/runs/valid_b3_lr1e-3_s0_20261209_164414/metrics.json |
| b3_lr1e-3_s1 | 37.42 | 39.95 | 17.49 | 45.17 | 38.81 | 82.54 | D:/DH/261/DL/wt_final/runs/valid_b3_lr1e-3_s1_20261209_164609/metrics.json |
| b3_lr1e-3_s2 | 37.23 | 39.94 | 17.35 | 45.38 | 38.44 | 82.33 | D:/DH/261/DL/wt_final/runs/valid_b3_lr1e-3_s2_20261209_164806/metrics.json |
| **B3 (decoder-only) trung bình** | 37.09 ± 0.41 | 39.79 ± 0.28 | 17.30 ± 0.21 | 44.81 ± 0.81 | 38.75 ± 0.29 | 82.38 ± 0.14 | trung bình của 3 dòng trên |

IoU theo lớp (ACDC valid), đơn vị %; B2/B3 là mean ± std qua seed.

| Lớp | B0 (checkpoint gốc) | B1 (AdaBN exact) | B2 (BN affine) | B3 (decoder-only) |
|---|---|---|---|---|
| road | 48.81 | 47.60 | 87.28 ± 0.40 | 72.04 ± 1.00 |
| sidewalk | 19.83 | 34.44 | 58.85 ± 1.00 | 31.71 ± 0.26 |
| building | 47.38 | 56.40 | 81.67 ± 0.41 | 71.84 ± 0.66 |
| wall | 11.96 | 20.97 | 32.78 ± 0.41 | 14.85 ± 1.53 |
| fence | 11.28 | 16.85 | 28.23 ± 0.44 | 17.20 ± 2.39 |
| pole | 17.44 | 37.32 | 45.81 ± 0.72 | 34.12 ± 1.17 |
| traffic light | 33.48 | 45.23 | 56.31 ± 0.87 | 46.75 ± 0.57 |
| traffic sign | 30.25 | 36.29 | 52.73 ± 0.40 | 40.58 ± 0.15 |
| vegetation | 61.34 | 64.92 | 78.86 ± 0.53 | 69.78 ± 0.38 |
| terrain | 40.24 | 37.37 | 47.28 ± 1.20 | 42.32 ± 0.79 |
| sky | 41.65 | 40.32 | 91.98 ± 0.43 | 89.30 ± 0.25 |
| person | 14.90 | 4.29 | 46.29 ± 1.14 | 28.29 ± 0.19 |
| rider | 5.51 | 4.12 | 26.65 ± 0.21 | 17.47 ± 2.44 |
| car | 35.56 | 41.31 | 73.20 ± 0.40 | 58.47 ± 0.69 |
| truck | 5.38 | 20.20 | 29.01 ± 1.15 | 11.19 ± 0.29 |
| bus | 9.53 | 11.27 | 12.15 ± 3.47 | 4.17 ± 0.87 |
| train | 5.42 | 10.17 | 26.66 ± 3.22 | 14.65 ± 1.05 |
| motorcycle | 10.00 | 7.55 | 16.56 ± 0.88 | 13.52 ± 1.02 |
| bicycle | 31.70 | 10.39 | 38.81 ± 3.78 | 26.50 ± 2.62 |

Nguồn bảng IoU: D:/DH/261/DL/DL-Assignment-261/runs/eval_b0_acdc_valid_20261128_134751/metrics.json; D:/DH/261/DL/wt_final/runs/valid_b1_adabn_exact_20261209_163552/metrics.json; D:/DH/261/DL/wt_final/runs/valid_b2_lr3e-3_s0_20261209_163802/metrics.json; D:/DH/261/DL/wt_final/runs/valid_b2_lr3e-3_s1_20261209_164009/metrics.json; D:/DH/261/DL/wt_final/runs/valid_b2_lr3e-3_s2_20261209_164213/metrics.json; D:/DH/261/DL/wt_final/runs/valid_b3_lr1e-3_s0_20261209_164414/metrics.json; D:/DH/261/DL/wt_final/runs/valid_b3_lr1e-3_s1_20261209_164609/metrics.json; D:/DH/261/DL/wt_final/runs/valid_b3_lr1e-3_s2_20261209_164806/metrics.json

### ACDC val chính thức 406 ảnh (TẬP TEST); 406 ảnh

Đơn vị %. Dòng "trung bình" = mean ± std (ddof=1) của các dòng seed liền trên.

| Mô hình | mIoU | fog | night | rain | snow | pixel_acc | Nguồn (metrics.json) |
|---|---|---|---|---|---|---|---|
| b0_original | — | — | — | — | — | — | A không chạy B0 trên test |
| b1_adabn_exact | 28.56 | 41.00 | 14.50 | 34.64 | 26.10 | 63.58 | D:/DH/261/DL/wt_final/runs/test406_b1_adabn_exact_20261209_165918/metrics.json |
| b2_lr3e-3_s0 | 47.89 | 60.76 | 33.04 | 51.47 | 49.62 | 87.47 | D:/DH/261/DL/wt_final/runs/test406_b2_lr3e-3_s0_20261209_170118/metrics.json |
| b2_lr3e-3_s1 | 47.90 | 60.54 | 33.40 | 51.26 | 49.73 | 87.62 | D:/DH/261/DL/wt_final/runs/test406_b2_lr3e-3_s1_20261209_170306/metrics.json |
| b2_lr3e-3_s2 | 48.07 | 62.08 | 32.72 | 51.65 | 49.79 | 87.43 | D:/DH/261/DL/wt_final/runs/test406_b2_lr3e-3_s2_20261209_170442/metrics.json |
| **B2 (BN affine) trung bình** | 47.95 ± 0.10 | 61.13 ± 0.84 | 33.05 ± 0.34 | 51.46 ± 0.19 | 49.71 ± 0.09 | 87.51 ± 0.10 | trung bình của 3 dòng trên |
| b3_lr1e-3_s0 | 35.92 | 50.16 | 18.57 | 40.84 | 37.29 | 80.84 | D:/DH/261/DL/wt_final/runs/test406_b3_lr1e-3_s0_20261209_170619/metrics.json |
| b3_lr1e-3_s1 | 35.93 | 50.03 | 18.91 | 40.37 | 37.25 | 81.26 | D:/DH/261/DL/wt_final/runs/test406_b3_lr1e-3_s1_20261209_170755/metrics.json |
| b3_lr1e-3_s2 | 36.00 | 49.51 | 18.88 | 40.84 | 37.45 | 81.27 | D:/DH/261/DL/wt_final/runs/test406_b3_lr1e-3_s2_20261209_170930/metrics.json |
| **B3 (decoder-only) trung bình** | 35.95 ± 0.04 | 49.90 ± 0.34 | 18.79 ± 0.19 | 40.68 ± 0.27 | 37.33 ± 0.10 | 81.12 ± 0.24 | trung bình của 3 dòng trên |

IoU theo lớp (ACDC val chính thức 406 ảnh), đơn vị %; B2/B3 là mean ± std qua seed.

| Lớp | B0 (checkpoint gốc) | B1 (AdaBN exact) | B2 (BN affine) | B3 (decoder-only) |
|---|---|---|---|---|
| road | — | 50.54 | 86.24 ± 0.36 | 71.43 ± 1.38 |
| sidewalk | — | 35.99 | 56.08 ± 0.86 | 33.95 ± 0.45 |
| building | — | 43.56 | 74.90 ± 0.11 | 63.57 ± 0.15 |
| wall | — | 18.74 | 32.32 ± 0.25 | 16.08 ± 1.62 |
| fence | — | 19.15 | 27.05 ± 0.28 | 12.57 ± 2.36 |
| pole | — | 34.15 | 45.20 ± 0.31 | 34.95 ± 1.04 |
| traffic light | — | 49.42 | 61.00 ± 0.78 | 51.41 ± 0.59 |
| traffic sign | — | 38.45 | 50.01 ± 0.40 | 38.59 ± 0.20 |
| vegetation | — | 66.41 | 79.43 ± 0.14 | 72.22 ± 0.35 |
| terrain | — | 27.75 | 36.94 ± 0.27 | 30.09 ± 0.52 |
| sky | — | 41.94 | 90.35 ± 0.08 | 87.23 ± 0.51 |
| person | — | 9.11 | 46.57 ± 0.54 | 27.49 ± 0.57 |
| rider | — | 1.71 | 17.43 ± 0.24 | 12.87 ± 0.54 |
| car | — | 42.10 | 77.29 ± 0.30 | 63.00 ± 1.06 |
| truck | — | 17.26 | 23.14 ± 1.38 | 7.10 ± 0.20 |
| bus | — | 11.86 | 26.59 ± 3.44 | 19.26 ± 3.67 |
| train | — | 20.69 | 46.33 ± 2.20 | 26.44 ± 1.60 |
| motorcycle | — | 6.80 | 16.10 ± 1.39 | 4.98 ± 0.51 |
| bicycle | — | 7.06 | 18.15 ± 0.54 | 9.87 ± 1.01 |

Nguồn bảng IoU: D:/DH/261/DL/wt_final/runs/test406_b1_adabn_exact_20261209_165918/metrics.json; D:/DH/261/DL/wt_final/runs/test406_b2_lr3e-3_s0_20261209_170118/metrics.json; D:/DH/261/DL/wt_final/runs/test406_b2_lr3e-3_s1_20261209_170306/metrics.json; D:/DH/261/DL/wt_final/runs/test406_b2_lr3e-3_s2_20261209_170442/metrics.json; D:/DH/261/DL/wt_final/runs/test406_b3_lr1e-3_s0_20261209_170619/metrics.json; D:/DH/261/DL/wt_final/runs/test406_b3_lr1e-3_s1_20261209_170755/metrics.json; D:/DH/261/DL/wt_final/runs/test406_b3_lr1e-3_s2_20261209_170930/metrics.json

### ACDC test-clean 267 ảnh (TẬP TEST); 267 ảnh

Đơn vị %. Dòng "trung bình" = mean ± std (ddof=1) của các dòng seed liền trên.

| Mô hình | mIoU | fog | night | rain | snow | pixel_acc | Nguồn (metrics.json) |
|---|---|---|---|---|---|---|---|
| b0_original | — | — | — | — | — | — | A không chạy B0 trên test |
| b1_adabn_exact | 26.05 | 42.72 | 14.50 | 33.14 | 28.30 | 61.10 | D:/DH/261/DL/wt_final/runs/testclean267_b1_adabn_exact_20261209_171258/metrics.json |
| b2_lr3e-3_s0 | 45.27 | 53.84 | 33.04 | 51.08 | 52.71 | 85.28 | D:/DH/261/DL/wt_final/runs/testclean267_b2_lr3e-3_s0_20261209_171400/metrics.json |
| b2_lr3e-3_s1 | 45.32 | 55.38 | 33.40 | 50.68 | 53.40 | 85.53 | D:/DH/261/DL/wt_final/runs/testclean267_b2_lr3e-3_s1_20261209_171503/metrics.json |
| b2_lr3e-3_s2 | 45.11 | 56.54 | 32.72 | 50.98 | 51.64 | 85.19 | D:/DH/261/DL/wt_final/runs/testclean267_b2_lr3e-3_s2_20261209_171607/metrics.json |
| **B2 (BN affine) trung bình** | 45.23 ± 0.11 | 55.25 ± 1.35 | 33.05 ± 0.34 | 50.92 ± 0.21 | 52.58 ± 0.89 | 85.34 ± 0.18 | trung bình của 3 dòng trên |
| b3_lr1e-3_s0 | 32.33 | 43.92 | 18.57 | 40.58 | 39.80 | 77.12 | D:/DH/261/DL/wt_final/runs/testclean267_b3_lr1e-3_s0_20261209_171711/metrics.json |
| b3_lr1e-3_s1 | 32.46 | 43.54 | 18.91 | 40.32 | 40.06 | 77.80 | D:/DH/261/DL/wt_final/runs/testclean267_b3_lr1e-3_s1_20261209_171815/metrics.json |
| b3_lr1e-3_s2 | 32.50 | 43.67 | 18.88 | 41.01 | 41.40 | 77.86 | D:/DH/261/DL/wt_final/runs/testclean267_b3_lr1e-3_s2_20261209_171919/metrics.json |
| **B3 (decoder-only) trung bình** | 32.43 ± 0.09 | 43.71 ± 0.20 | 18.79 ± 0.19 | 40.64 ± 0.35 | 40.42 ± 0.86 | 77.59 ± 0.41 | trung bình của 3 dòng trên |

IoU theo lớp (ACDC test-clean 267 ảnh), đơn vị %; B2/B3 là mean ± std qua seed.

| Lớp | B0 (checkpoint gốc) | B1 (AdaBN exact) | B2 (BN affine) | B3 (decoder-only) |
|---|---|---|---|---|
| road | — | 49.21 | 84.18 ± 0.48 | 67.69 ± 1.87 |
| sidewalk | — | 31.97 | 52.33 ± 0.93 | 27.99 ± 0.39 |
| building | — | 43.60 | 73.46 ± 0.30 | 61.04 ± 0.13 |
| wall | — | 16.99 | 28.85 ± 0.25 | 12.74 ± 1.79 |
| fence | — | 14.54 | 24.26 ± 0.29 | 9.71 ± 1.62 |
| pole | — | 32.28 | 44.63 ± 0.32 | 34.48 ± 1.06 |
| traffic light | — | 45.51 | 54.79 ± 1.06 | 47.51 ± 0.59 |
| traffic sign | — | 30.75 | 40.61 ± 0.19 | 31.13 ± 0.19 |
| vegetation | — | 60.73 | 75.51 ± 0.21 | 66.91 ± 0.37 |
| terrain | — | 21.34 | 29.64 ± 0.41 | 22.29 ± 0.56 |
| sky | — | 37.95 | 85.99 ± 0.08 | 81.41 ± 0.83 |
| person | — | 7.93 | 43.12 ± 0.63 | 22.98 ± 0.78 |
| rider | — | 0.36 | 4.95 ± 0.71 | 1.86 ± 0.43 |
| car | — | 37.68 | 76.35 ± 0.20 | 61.11 ± 1.46 |
| truck | — | 19.72 | 38.95 ± 1.82 | 11.96 ± 0.86 |
| bus | — | 12.28 | 29.70 ± 3.51 | 18.65 ± 3.24 |
| train | — | 16.70 | 44.24 ± 1.86 | 25.16 ± 1.49 |
| motorcycle | — | 7.73 | 15.50 ± 1.63 | 5.16 ± 0.38 |
| bicycle | — | 7.72 | 12.36 ± 0.45 | 6.36 ± 0.68 |

Nguồn bảng IoU: D:/DH/261/DL/wt_final/runs/testclean267_b1_adabn_exact_20261209_171258/metrics.json; D:/DH/261/DL/wt_final/runs/testclean267_b2_lr3e-3_s0_20261209_171400/metrics.json; D:/DH/261/DL/wt_final/runs/testclean267_b2_lr3e-3_s1_20261209_171503/metrics.json; D:/DH/261/DL/wt_final/runs/testclean267_b2_lr3e-3_s2_20261209_171607/metrics.json; D:/DH/261/DL/wt_final/runs/testclean267_b3_lr1e-3_s0_20261209_171711/metrics.json; D:/DH/261/DL/wt_final/runs/testclean267_b3_lr1e-3_s1_20261209_171815/metrics.json; D:/DH/261/DL/wt_final/runs/testclean267_b3_lr1e-3_s2_20261209_171919/metrics.json

### Cityscapes val (điều kiện bình thường); 500 ảnh

Đơn vị %. Dòng "trung bình" = mean ± std (ddof=1) của các dòng seed liền trên.

| Mô hình | mIoU | pixel_acc | Nguồn (metrics.json) |
|---|---|---|---|
| b0_original | 74.60 | 95.67 | D:/DH/261/DL/DL-Assignment-261/runs/eval_b0_cityscapes_20261128_134931/metrics.json |
| b1_adabn_exact | 55.62 | 91.34 | D:/DH/261/DL/wt_final/runs/cityscapes_b1_adabn_exact_20261209_172805/metrics.json |
| b2_lr3e-3_s0 | 64.46 | 93.53 | D:/DH/261/DL/wt_final/runs/cityscapes_b2_lr3e-3_s0_20261209_173012/metrics.json |
| b2_lr3e-3_s1 | 65.23 | 93.81 | D:/DH/261/DL/wt_final/runs/cityscapes_b2_lr3e-3_s1_20261209_173212/metrics.json |
| b2_lr3e-3_s2 | 64.60 | 93.61 | D:/DH/261/DL/wt_final/runs/cityscapes_b2_lr3e-3_s2_20261209_173410/metrics.json |
| **B2 (BN affine) trung bình** | 64.76 ± 0.41 | 93.65 ± 0.15 | trung bình của 3 dòng trên |
| b3_lr1e-3_s0 | 64.01 | 93.43 | D:/DH/261/DL/wt_final/runs/cityscapes_b3_lr1e-3_s0_20261209_173612/metrics.json |
| b3_lr1e-3_s1 | 63.83 | 93.51 | D:/DH/261/DL/wt_final/runs/cityscapes_b3_lr1e-3_s1_20261209_173813/metrics.json |
| b3_lr1e-3_s2 | 64.71 | 93.99 | D:/DH/261/DL/wt_final/runs/cityscapes_b3_lr1e-3_s2_20261209_174023/metrics.json |
| **B3 (decoder-only) trung bình** | 64.18 ± 0.46 | 93.65 ± 0.30 | trung bình của 3 dòng trên |

IoU theo lớp (Cityscapes val), đơn vị %; B2/B3 là mean ± std qua seed.

| Lớp | B0 (checkpoint gốc) | B1 (AdaBN exact) | B2 (BN affine) | B3 (decoder-only) |
|---|---|---|---|---|
| road | 97.94 | 95.78 | 96.11 ± 0.27 | 96.89 ± 0.21 |
| sidewalk | 83.50 | 72.89 | 76.81 ± 0.41 | 79.09 ± 0.80 |
| building | 91.62 | 84.46 | 88.42 ± 0.08 | 87.62 ± 0.93 |
| wall | 48.62 | 25.61 | 38.58 ± 0.23 | 32.01 ± 1.33 |
| fence | 55.51 | 34.16 | 40.37 ± 1.57 | 44.72 ± 2.17 |
| pole | 60.96 | 48.66 | 54.23 ± 0.52 | 53.55 ± 0.56 |
| traffic light | 68.53 | 58.79 | 59.71 ± 0.33 | 57.81 ± 1.71 |
| traffic sign | 76.27 | 55.10 | 70.15 ± 0.49 | 69.55 ± 0.75 |
| vegetation | 92.11 | 88.84 | 89.56 ± 0.29 | 89.77 ± 0.51 |
| terrain | 64.30 | 44.43 | 51.13 ± 0.82 | 52.10 ± 4.05 |
| sky | 94.46 | 62.39 | 86.02 ± 1.47 | 79.54 ± 2.70 |
| person | 80.52 | 50.05 | 71.38 ± 0.23 | 72.11 ± 0.86 |
| rider | 56.86 | 19.58 | 40.14 ± 2.83 | 50.43 ± 1.10 |
| car | 94.50 | 89.14 | 91.56 ± 0.13 | 92.63 ± 0.16 |
| truck | 68.39 | 43.77 | 57.17 ± 1.74 | 45.83 ± 1.39 |
| bus | 79.39 | 64.74 | 62.14 ± 2.01 | 71.08 ± 2.55 |
| train | 71.91 | 42.66 | 59.48 ± 0.71 | 51.47 ± 4.06 |
| motorcycle | 55.74 | 22.25 | 31.90 ± 2.29 | 24.82 ± 1.98 |
| bicycle | 76.17 | 53.55 | 65.57 ± 0.80 | 68.43 ± 0.91 |

Nguồn bảng IoU: D:/DH/261/DL/DL-Assignment-261/runs/eval_b0_cityscapes_20261128_134931/metrics.json; D:/DH/261/DL/wt_final/runs/cityscapes_b1_adabn_exact_20261209_172805/metrics.json; D:/DH/261/DL/wt_final/runs/cityscapes_b2_lr3e-3_s0_20261209_173012/metrics.json; D:/DH/261/DL/wt_final/runs/cityscapes_b2_lr3e-3_s1_20261209_173212/metrics.json; D:/DH/261/DL/wt_final/runs/cityscapes_b2_lr3e-3_s2_20261209_173410/metrics.json; D:/DH/261/DL/wt_final/runs/cityscapes_b3_lr1e-3_s0_20261209_173612/metrics.json; D:/DH/261/DL/wt_final/runs/cityscapes_b3_lr1e-3_s1_20261209_173813/metrics.json; D:/DH/261/DL/wt_final/runs/cityscapes_b3_lr1e-3_s2_20261209_174023/metrics.json

## Chọn LR (acdc_valid)

### Lưới 20 epoch

**B2 (BN affine)** (20 epoch; n=3 seed; đơn vị %)

| LR | mean ± std | từng seed | chọn | nguồn (final.json) |
|---|---|---|---|---|
| 1e-3 | 47.36 ± 0.15 | 47.26, 47.53, 47.28 |  | D:/DH/261/DL/train_out/e20/b2_lr1e-3_s0/final.json, D:/DH/261/DL/train_out/e20/b2_lr1e-3_s1/final.json, D:/DH/261/DL/train_out/e20/b2_lr1e-3_s2/final.json |
| 3e-3 | 49.01 ± 0.35 | 48.62, 49.28, 49.12 | CHỌN | D:/DH/261/DL/train_out/e20/b2_lr3e-3_s0/final.json, D:/DH/261/DL/train_out/e20/b2_lr3e-3_s1/final.json, D:/DH/261/DL/train_out/e20/b2_lr3e-3_s2/final.json |
| 1e-2 | 47.87 ± 0.66 | 47.52, 48.63, 47.46 |  | D:/DH/261/DL/train_out/e20/b2_lr1e-2_s0/final.json, D:/DH/261/DL/train_out/e20/b2_lr1e-2_s1/final.json, D:/DH/261/DL/train_out/e20/b2_lr1e-2_s2/final.json |

LR chọn 3e-3 là LR có mean cao nhất.

**B3 (decoder-only)** (20 epoch; n=3 seed; đơn vị %)

| LR | mean ± std | từng seed | chọn | nguồn (final.json) |
|---|---|---|---|---|
| 1e-3 | 37.09 ± 0.41 | 36.63, 37.42, 37.23 | CHỌN | D:/DH/261/DL/train_out/e20/b3_lr1e-3_s0/final.json, D:/DH/261/DL/train_out/e20/b3_lr1e-3_s1/final.json, D:/DH/261/DL/train_out/e20/b3_lr1e-3_s2/final.json |
| 3e-3 | 37.12 ± 0.34 | 36.74, 37.32, 37.32 |  | D:/DH/261/DL/train_out/e20/b3_lr3e-3_s0/final.json, D:/DH/261/DL/train_out/e20/b3_lr3e-3_s1/final.json, D:/DH/261/DL/train_out/e20/b3_lr3e-3_s2/final.json |
| 1e-2 | 37.18 ± 0.33 | 36.80, 37.33, 37.41 |  | D:/DH/261/DL/train_out/e20/b3_lr1e-2_s0/final.json, D:/DH/261/DL/train_out/e20/b3_lr1e-2_s1/final.json, D:/DH/261/DL/train_out/e20/b3_lr1e-2_s2/final.json |

LR có mean cao nhất là 1e-2; chênh so với LR chọn 1e-3 là 0.09 điểm % (≤ 0.10), nên theo quy tắc hoà chọn LR nhỏ nhất trong nhóm hoà.

### Lưới 16 epoch

**B2 (BN affine)** (16 epoch; n=3 seed; đơn vị %)

| LR | mean ± std | từng seed | chọn | nguồn (final.json) |
|---|---|---|---|---|
| 1e-3 | 46.74 ± 0.28 | 47.05, 46.49, 46.69 | CHỌN | D:/DH/261/DL/train_out/b2_lr1e-3_s0/final.json, D:/DH/261/DL/train_out/b2_lr1e-3_s1/final.json, D:/DH/261/DL/train_out/b2_lr1e-3_s2/final.json |
| 1e-4 | 41.67 ± 0.14 | 41.83, 41.57, 41.62 |  | D:/DH/261/DL/train_out/b2_lr1e-4_s0/final.json, D:/DH/261/DL/train_out/b2_lr1e-4_s1/final.json, D:/DH/261/DL/train_out/b2_lr1e-4_s2/final.json |

LR chọn 1e-3 là LR có mean cao nhất.

**B3 (decoder-only)** (16 epoch; n=3 seed; đơn vị %)

| LR | mean ± std | từng seed | chọn | nguồn (final.json) |
|---|---|---|---|---|
| 1e-3 | 36.92 ± 0.26 | 37.16, 36.95, 36.64 | CHỌN | D:/DH/261/DL/train_out/b3_lr1e-3_s0/final.json, D:/DH/261/DL/train_out/b3_lr1e-3_s1/final.json, D:/DH/261/DL/train_out/b3_lr1e-3_s2/final.json |
| 1e-4 | 36.17 ± 0.32 | 36.37, 36.34, 35.80 |  | D:/DH/261/DL/train_out/b3_lr1e-4_s0/final.json, D:/DH/261/DL/train_out/b3_lr1e-4_s1/final.json, D:/DH/261/DL/train_out/b3_lr1e-4_s2/final.json |

LR chọn 1e-3 là LR có mean cao nhất.

## Thời gian huấn luyện 6 run chính

| Run | epoch | bước | batch | GPU | thời gian (s) | các lần gọi (s) | nguồn |
|---|---|---|---|---|---|---|---|
| b2_lr3e-3_s0 | 20 | 11980 | 2 | NVIDIA GeForce RTX 3050 Laptop GPU | 2061.0 | 2061.0 | D:/DH/261/DL/DL-Assignment-261/runs/train_b2_lr3e-3_s0_20261209_060935/log.txt; D:/DH/261/DL/train_out/e20/b2_lr3e-3_s0/final.json |
| b2_lr3e-3_s1 | 20 | 11980 | 2 | NVIDIA GeForce RTX 3050 Laptop GPU | 1981.8 | 1981.8 | D:/DH/261/DL/DL-Assignment-261/runs/train_b2_lr3e-3_s1_20261209_064356/log.txt; D:/DH/261/DL/train_out/e20/b2_lr3e-3_s1/final.json |
| b2_lr3e-3_s2 | 20 | 11980 | 2 | NVIDIA GeForce RTX 3050 Laptop GPU | 2197.6 | 2197.6 | D:/DH/261/DL/DL-Assignment-261/runs/train_b2_lr3e-3_s2_20261209_071659/log.txt; D:/DH/261/DL/train_out/e20/b2_lr3e-3_s2/final.json |
| b3_lr1e-3_s0 | 20 | 11980 | 2 | NVIDIA GeForce RTX 3050 Laptop GPU | 1788.7 | 1788.7 | D:/DH/261/DL/DL-Assignment-261/runs/train_b3_lr1e-3_s0_20261209_021715/log.txt; D:/DH/261/DL/train_out/e20/b3_lr1e-3_s0/final.json |
| b3_lr1e-3_s1 | 20 | 11980 | 2 | NVIDIA GeForce RTX 3050 Laptop GPU | 1750.3 | 1750.3 | D:/DH/261/DL/DL-Assignment-261/runs/train_b3_lr1e-3_s1_20261209_024704/log.txt; D:/DH/261/DL/train_out/e20/b3_lr1e-3_s1/final.json |
| b3_lr1e-3_s2 | 20 | 11980 | 2 | NVIDIA GeForce RTX 3050 Laptop GPU | 1776.6 | 1776.6 | D:/DH/261/DL/DL-Assignment-261/runs/train_b3_lr1e-3_s2_20261209_031615/log.txt; D:/DH/261/DL/train_out/e20/b3_lr1e-3_s2/final.json |

## Ngân sách huấn luyện

- Cấu hình chung: 20 epoch, 11.980 bước (số bước trong bảng thời gian ở trên), batch 2, crop 512x1024, Adam, poly 0,9, weight decay 0. Số tham số train: B2 15.792, B3 300.307.
- Thời gian là số đo trên RTX 3050 Laptop (4 GiB VRAM), fp32, một lần gọi liên tục; lấy từ dòng "thời gian lần gọi này" của log. Thời gian gồm cả 5 lần đánh giá `acdc_valid` ở epoch 4, 8, 12, 16, 20. Thời gian trên GPU khác (ví dụ T4 của Colab) chưa đo.
- Bộ nhớ GPU đỉnh ghi ở cùng dòng log: B2 `max_allocated_gib` 1.036 và `max_reserved_gib` 1.754; B3 `max_allocated_gib` 0.477 và `max_reserved_gib` 1.754 (`runs/train_b2_lr3e-3_s0_20261209_060935/log.txt`, `runs/train_b3_lr1e-3_s0_20261209_021715/log.txt`).

## Giới hạn

1. **Số trên `valid` lạc quan.** `acdc_valid` vừa dùng để chọn checkpoint (epoch tốt nhất) và chọn LR, vừa dùng để báo số (ghi chú trong `final.json`). Số trên `valid` không dùng làm kết quả cuối; kết quả cuối đọc ở `test406` và `testclean267`.
2. **Công sức dò LR không cân bằng với P.** B2/B3 được dò LR trên `acdc_valid` (4 mức LR qua hai lưới: 1e-4 và 1e-3 ở 16 epoch; 1e-3, 3e-3, 1e-2 ở 20 epoch; mỗi mức 3 seed), còn phương pháp P dùng cấu hình cố định, không dò LR.
3. **Std chỉ qua seed.** Std (ddof=1, n=3) chỉ phản ánh khác biệt giữa 3 seed huấn luyện trên cùng một split; chưa đo biến thiên giữa các split hay giữa các tập ảnh. B1 là một mô hình tất định nên không có std.
4. **Test-clean và valid dùng chung một recording ban đêm.** Nhóm night của `testclean267` (106 ảnh) có 56 ảnh thuộc recording 0351, là recording night duy nhất của `acdc_valid` (`splits/acdc_split_summary.md:15`, `:26`). mIoU night trên `testclean267` vì vậy không hoàn toàn độc lập với `valid`. Night của `valid` (93 ảnh) cũng chỉ gồm một recording.
5. **Một run đã resume, không nằm trong 6 checkpoint chính.** `b2_lr1e-2_s0` (lưới dò LR) được resume sau epoch 4 (bước 2396); log `grid_b2b3_e20_lr_resume_20261209_1155.log` dòng 34 ghi "resume sau epoch 4". Việc dừng do Windows Update là thông tin của người chạy, log không ghi lý do. Run này là một trong 3 seed của B2 ở LR 1e-2 trong bảng chọn LR; sáu checkpoint chính (`b2_lr3e-3_s0/1/2`, `b3_lr1e-3_s0/1/2`) có log huấn luyện liên tục, không có dòng resume nào.
6. **Một cấu hình đánh giá.** Mọi số là single-scale, không flip, độ phân giải gốc; chưa có kết quả ở độ phân giải khác.
7. **Bản 20 epoch là bản chính.** Bản chính là bản 20 epoch theo quyết định chốt trước khi có số 20 epoch; số 16 epoch giữ trong bảng Chọn LR.
