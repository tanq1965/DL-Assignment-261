# FINDINGS_B0: mô hình gốc (B0) yếu ở đâu

Tài liệu nội bộ, tiếng Việt. Mọi con số do `scripts/analyze_findings.py` sinh từ các `metrics.json` đã có; không chạy lại mô hình, không đọc ảnh, không dùng tập test ACDC. Chỉ mô tả số liệu, không diễn giải thành nguyên nhân. Số thập phân dùng dấu chấm; hàng nghìn dùng dấu phẩy; IoU và mIoU tính bằng phần trăm; các hiệu và mức giảm tính từ giá trị chưa làm tròn, nên có thể lệch 0.01 so với hiệu của hai số đã làm tròn trong bảng.

## 0. Nguồn

| Vai trò | Thư mục run | sha256 `metrics.json` | Ngày chạy (từ log.txt) |
|---|---|---|---|
| b0_acdc | `eval_b0_acdc_valid_20261128_134751` | `ac53c5bdec956f7447e8969d7cd9ec30e20c5aad2a024d238951876e626502ab` | 2026-11-28 |
| b0_cityscapes | `eval_b0_cityscapes_20261128_134931` | `2d61fe648163e59895730890a5b89bbf30aac43ae19e31d2c0cb64107344534b` | 2026-11-28 |
| b0_cityscapes_alt | `eval_b0_cityscapes_20261127_235719` | `1f85c09fa31fa394d5f88caaa9449297ea1f822ccdbd1e17c8a072619ca17929` | 2026-11-27 |
| b1_momentum | `eval_b1_adabn_acdc_valid_20261128_134429` | `63accfc76cede6d07c835b5b30178e8225905836c4ca01f0056e0de80505a72f` | 2026-11-28 |
| b1_pooled1 | `eval_b1s_adabn_pooled1_acdc_valid_20261128_134614` | `cff0fa2d235a092c9d55b8a29fb9ed7aaa99bda75964bb0add31e203829db26d` | 2026-11-28 |
| b1_exact | `eval_b1x_adabn_exact_acdc_valid_20261128_202202` | `d4706a7023e4225de6c4bd285c7d4549d0d19970a380fbe7b420cab92559ac64` | 2026-11-28 |

Máy và phiên bản (dòng `GPU:` và `torch` trong `log.txt` của từng run; `metrics.json` không có thông tin máy):

- b0_acdc, b0_cityscapes, b0_cityscapes_alt, b1_momentum, b1_pooled1, b1_exact: GPU: NVIDIA GeForce RTX 3050 Laptop GPU; VRAM 4.00 GiB; CUDA của torch 13.0; torch 2.11.0+cu130; luồng CPU torch=6; CPU logic=12

Commit (`git rev-parse HEAD`) lúc sinh tài liệu: `23f89875542af57a6bf9a2848e38b5cd9f2a17f9`.
File chưa commit lúc sinh (`git status --short`, không tính chính tài liệu này): không có.

Kiểm khớp IoU/mIoU tính lại từ `confusion_matrix` với khoá `iou`/`miou` (công thức chuẩn TP/(TP+FP+FN); không dùng `iou_plus1`): 6 run, 22 khối (tổng hoặc điều kiện) × 19 lớp, 440 giá trị đã kiểm (IoU từng lớp, mIoU); sai lệch lớn nhất 1.110e-16 (ngưỡng 1e-09).

Bản Cityscapes thứ hai (`b0_cityscapes_alt`) có cùng `confusion_matrix` với bản chính: có.

Lệnh sinh tài liệu này:

```
python -X utf8 scripts/analyze_findings.py \
  --b0-acdc runs/eval_b0_acdc_valid_20261128_134751 \
  --b0-cityscapes runs/eval_b0_cityscapes_20261128_134931 \
  --b0-cityscapes-alt runs/eval_b0_cityscapes_20261127_235719 \
  --b1-momentum runs/eval_b1_adabn_acdc_valid_20261128_134429 \
  --b1-pooled1 runs/eval_b1s_adabn_pooled1_acdc_valid_20261128_134614 \
  --b1-exact runs/eval_b1x_adabn_exact_acdc_valid_20261128_202202 \
  --out docs/FINDINGS_B0.md \
  --expect b0_acdc=ac53c5bd \
  --expect b0_cityscapes=2d61fe64 \
  --expect b0_cityscapes_alt=1f85c09f \
  --expect b1_momentum=63accfc7 \
  --expect b1_pooled1=cff0fa2d \
  --expect b1_exact=d4706a70
```

## 1. Cityscapes val so với ACDC valid (B0)

mIoU: Cityscapes val 74.60 (500 ảnh), ACDC valid 25.35 (402 ảnh). Pixel acc: Cityscapes val 95.67, ACDC valid 60.50.

Mức giảm = IoU Cityscapes val − IoU ACDC valid (tổng), đơn vị điểm phần trăm. Hai tập khác số ảnh và phân bố lớp; số này mô tả chênh lệch, không phải bằng chứng về nguyên nhân. Sắp theo mức giảm giảm dần; hoà thì theo chỉ số lớp tăng dần; lớp thiếu IoU ở một trong hai tập (TP+FP+FN = 0) để cuối bảng theo chỉ số lớp.

| Lớp | IoU Cityscapes val | IoU ACDC valid | Mức giảm (điểm) |
|---|---:|---:|---:|
| bus | 79.39 | 9.53 | +69.86 |
| train | 71.91 | 5.42 | +66.49 |
| person | 80.52 | 14.90 | +65.61 |
| sidewalk | 83.50 | 19.83 | +63.67 |
| truck | 68.39 | 5.38 | +63.01 |
| car | 94.50 | 35.56 | +58.94 |
| sky | 94.46 | 41.65 | +52.81 |
| rider | 56.86 | 5.51 | +51.35 |
| road | 97.94 | 48.81 | +49.14 |
| traffic sign | 76.27 | 30.25 | +46.02 |
| motorcycle | 55.74 | 10.00 | +45.74 |
| bicycle | 76.17 | 31.70 | +44.47 |
| building | 91.62 | 47.38 | +44.24 |
| fence | 55.51 | 11.28 | +44.23 |
| pole | 60.96 | 17.44 | +43.52 |
| wall | 48.62 | 11.96 | +36.65 |
| traffic light | 68.53 | 33.48 | +35.06 |
| vegetation | 92.11 | 61.34 | +30.77 |
| terrain | 64.30 | 40.24 | +24.06 |

## 2. Theo điều kiện (B0, ACDC valid)

Night trong validation chỉ có một recording (GOPR0351), nên số của night phụ thuộc nhiều vào một cảnh quay. `n_classes_in_mean` là số lớp có TP+FP+FN > 0 (vào trung bình).

| Điều kiện | Số ảnh | mIoU | Pixel acc | Điểm ảnh có nhãn | n_classes_in_mean |
|---|---:|---:|---:|---:|---:|
| tổng | 402 | 25.35 | 60.50 | 782,871,973 | 19 |
| fog | 81 | 25.42 | 49.33 | 158,132,954 | 19 |
| night | 93 | 11.18 | 51.41 | 177,772,445 | 19 |
| rain | 154 | 32.74 | 73.47 | 306,340,901 | 19 |
| snow | 74 | 25.08 | 56.30 | 140,625,673 | 19 |

## 3. IoU 19 lớp × 4 điều kiện (B0, ACDC valid)

† = số điểm ảnh nhãn thật của lớp trong điều kiện đó < 0,1% tổng điểm ảnh có nhãn của điều kiện (hỗ trợ rất nhỏ, IoU nhiễu). † chỉ để hiển thị: lớp không bị loại khỏi trung bình hay xếp hạng. Lớp theo thứ tự chỉ số lớp.

| Lớp | fog | night | rain | snow |
|---|---:|---:|---:|---:|
| road | 35.11 | 57.61 | 47.18 | 57.49 |
| sidewalk | 31.85 | 9.66 | 26.19 | 20.05 |
| building | 38.05 | 36.95 | 61.53 | 38.11 |
| wall | 18.08 | 7.65 | 14.34 | 12.65 |
| fence | 16.00 | 2.28 | 9.28 | 14.73 |
| pole | 11.00 | 8.94 | 21.48 | 19.60 |
| traffic light | 14.20 | 2.07 † | 42.77 | 30.33 |
| traffic sign | 44.94 | 7.47 | 37.72 | 28.82 |
| vegetation | 68.27 | 35.91 | 78.98 | 58.18 |
| terrain | 58.82 | 4.04 | 53.63 | 0.78 |
| sky | 21.35 | 0.13 | 72.57 | 32.98 |
| person | 24.68 † | 16.11 | 11.10 | 22.35 |
| rider | 0.00 † | 0.16 † | 11.27 † | 15.97 † |
| car | 38.95 | 23.16 | 34.94 | 48.21 |
| truck | 6.28 | 0.04 † | 2.27 | 11.73 |
| bus | 0.01 † | 0.10 | 14.69 † | 22.71 |
| train | 0.00 † | 0.01 | 27.58 | 30.46 |
| motorcycle | 55.35 † | 0.00 † | 11.53 † | 0.00 † |
| bicycle | 0.00 † | 0.07 † | 43.08 | 11.32 † |

Điểm ảnh nhãn thật của từng lớp theo điều kiện (và % tổng điểm ảnh có nhãn của điều kiện):

| Lớp | fog | night | rain | snow |
|---|---:|---:|---:|---:|
| road | 27,343,384 (17.291%) | 49,436,100 (27.809%) | 41,216,849 (13.455%) | 22,884,602 (16.273%) |
| sidewalk | 4,765,581 (3.014%) | 21,097,506 (11.868%) | 16,667,941 (5.441%) | 6,599,729 (4.693%) |
| building | 23,507,382 (14.866%) | 34,312,290 (19.301%) | 82,141,906 (26.814%) | 27,742,790 (19.728%) |
| wall | 1,668,641 (1.055%) | 5,080,751 (2.858%) | 2,593,149 (0.846%) | 1,888,905 (1.343%) |
| fence | 2,888,223 (1.826%) | 3,228,126 (1.816%) | 1,901,485 (0.621%) | 2,502,723 (1.780%) |
| pole | 1,157,801 (0.732%) | 1,313,487 (0.739%) | 3,194,158 (1.043%) | 2,413,287 (1.716%) |
| traffic light | 188,375 (0.119%) | 68,970 (0.039%) | 745,217 (0.243%) | 351,126 (0.250%) |
| traffic sign | 662,371 (0.419%) | 737,481 (0.415%) | 912,194 (0.298%) | 715,654 (0.509%) |
| vegetation | 18,647,663 (11.792%) | 32,191,843 (18.108%) | 56,141,803 (18.327%) | 24,934,771 (17.731%) |
| terrain | 2,259,188 (1.429%) | 243,150 (0.137%) | 2,753,580 (0.899%) | 1,976,672 (1.406%) |
| sky | 70,369,615 (44.500%) | 23,043,259 (12.962%) | 89,515,668 (29.221%) | 44,351,567 (31.539%) |
| person | 67,005 (0.042%) | 264,659 (0.149%) | 314,980 (0.103%) | 170,608 (0.121%) |
| rider | 6,800 (0.004%) | 60,218 (0.034%) | 47,814 (0.016%) | 8,248 (0.006%) |
| car | 3,220,983 (2.037%) | 2,840,486 (1.598%) | 6,440,083 (2.102%) | 2,054,766 (1.461%) |
| truck | 1,330,156 (0.841%) | 74,744 (0.042%) | 688,534 (0.225%) | 1,456,869 (1.036%) |
| bus | 2,981 (0.002%) | 608,570 (0.342%) | 273,929 (0.089%) | 300,211 (0.213%) |
| train | 28,045 (0.018%) | 2,950,216 (1.660%) | 355,157 (0.116%) | 245,311 (0.174%) |
| motorcycle | 16,269 (0.010%) | 100,091 (0.056%) | 91,871 (0.030%) | 13,680 (0.010%) |
| bicycle | 2,491 (0.002%) | 120,498 (0.068%) | 344,583 (0.112%) | 14,154 (0.010%) |

## 4. Top-10 cặp nhầm lẫn mỗi điều kiện (B0, ACDC valid)

Ô ngoài đường chéo của confusion matrix của điều kiện, theo số điểm ảnh giảm dần (hoà: chỉ số lớp thật rồi lớp dự đoán tăng dần). Tỉ lệ = số điểm ảnh của ô / tổng điểm ảnh nhãn thật của lớp thật. † ở lớp thật theo định nghĩa mục 3.

### fog

| # | Lớp thật | Lớp dự đoán | Số điểm ảnh | % số điểm ảnh của lớp thật |
|---:|---|---|---:|---:|
| 1 | sky | road | 37,647,950 | 53.50 |
| 2 | sky | building | 13,345,590 | 18.96 |
| 3 | building | truck | 6,121,975 | 26.04 |
| 4 | vegetation | building | 2,627,517 | 14.09 |
| 5 | sky | truck | 1,494,060 | 2.12 |
| 6 | road | sidewalk | 1,375,359 | 5.03 |
| 7 | road | truck | 1,207,053 | 4.41 |
| 8 | sky | vegetation | 1,087,775 | 1.55 |
| 9 | fence | building | 969,297 | 33.56 |
| 10 | road | car | 882,177 | 3.23 |

### night

| # | Lớp thật | Lớp dự đoán | Số điểm ảnh | % số điểm ảnh của lớp thật |
|---:|---|---|---:|---:|
| 1 | sidewalk | road | 15,832,640 | 75.05 |
| 2 | sky | building | 13,692,884 | 59.42 |
| 3 | vegetation | building | 7,578,530 | 23.54 |
| 4 | vegetation | road | 6,758,748 | 21.00 |
| 5 | building | vegetation | 6,286,351 | 18.32 |
| 6 | sky | vegetation | 5,087,122 | 22.08 |
| 7 | sky | road | 3,371,134 | 14.63 |
| 8 | train | building | 2,245,162 | 76.10 |
| 9 | sidewalk | building | 1,645,720 | 7.80 |
| 10 | wall | building | 1,525,337 | 30.02 |

### rain

| # | Lớp thật | Lớp dự đoán | Số điểm ảnh | % số điểm ảnh của lớp thật |
|---:|---|---|---:|---:|
| 1 | sky | building | 14,972,562 | 16.73 |
| 2 | building | truck | 8,561,623 | 10.42 |
| 3 | sky | road | 5,227,956 | 5.84 |
| 4 | road | car | 4,443,081 | 10.78 |
| 5 | road | building | 4,394,683 | 10.66 |
| 6 | vegetation | building | 3,584,525 | 6.38 |
| 7 | sidewalk | building | 3,396,415 | 20.38 |
| 8 | road | sidewalk | 2,955,418 | 7.17 |
| 9 | road | truck | 2,546,839 | 6.18 |
| 10 | sidewalk | car | 2,478,650 | 14.87 |

### snow

| # | Lớp thật | Lớp dự đoán | Số điểm ảnh | % số điểm ảnh của lớp thật |
|---:|---|---|---:|---:|
| 1 | sky | building | 18,096,506 | 40.80 |
| 2 | sky | road | 5,409,566 | 12.20 |
| 3 | vegetation | building | 5,344,122 | 21.43 |
| 4 | building | truck | 5,145,790 | 18.55 |
| 5 | sidewalk | road | 3,892,669 | 58.98 |
| 6 | sky | vegetation | 2,214,641 | 4.99 |
| 7 | road | sidewalk | 1,776,837 | 7.76 |
| 8 | sky | fence | 1,633,594 | 3.68 |
| 9 | vegetation | fence | 1,255,892 | 5.04 |
| 10 | pole | building | 979,778 | 40.60 |

## 5. Lớp có IoU < 5% mỗi điều kiện (B0, ACDC valid)

Ngưỡng 5% đặt trước. † theo mục 3. Cột cuối: lớp dự đoán nhiều nhất ngoài chính nó cho lớp thật đó (hoà: chỉ số nhỏ hơn).

| Điều kiện | Lớp | IoU | Điểm ảnh nhãn thật | Dự đoán nhiều nhất thành (% hàng) |
|---|---|---:|---:|---|
| fog | rider † | 0.00 | 6,800 | truck (56.18%) |
| fog | bus † | 0.01 | 2,981 | car (54.85%) |
| fog | train † | 0.00 | 28,045 | car (61.67%) |
| fog | bicycle † | 0.00 | 2,491 | building (39.22%) |
| night | fence | 2.28 | 3,228,126 | building (37.15%) |
| night | traffic light † | 2.07 | 68,970 | building (60.79%) |
| night | terrain | 4.04 | 243,150 | road (36.06%) |
| night | sky | 0.13 | 23,043,259 | building (59.42%) |
| night | rider † | 0.16 | 60,218 | road (26.71%) |
| night | truck † | 0.04 | 74,744 | building (71.76%) |
| night | bus | 0.10 | 608,570 | car (51.40%) |
| night | train | 0.01 | 2,950,216 | building (76.10%) |
| night | motorcycle † | 0.00 | 100,091 | road (31.36%) |
| night | bicycle † | 0.07 | 120,498 | vegetation (43.04%) |
| rain | truck | 2.27 | 688,534 | car (45.41%) |
| snow | terrain | 0.78 | 1,976,672 | sidewalk (39.74%) |
| snow | motorcycle † | 0.00 | 13,680 | person (53.19%) |

IoU thấp nhất mỗi điều kiện (mô tả, không xếp hạng):

| Điều kiện | Lớp có IoU thấp nhất | IoU |
|---|---|---:|
| fog | rider † | 0.00 |
| night | motorcycle † | 0.00 |
| rain | truck | 2.27 |
| snow | motorcycle † | 0.00 |

## 6. B1 so với B0 (ACDC valid)

B1 exact là biến thể chính; momentum và pooled1 là độ nhạy. Hiệu = B1 − B0, điểm phần trăm.

| mIoU | tổng | fog | night | rain | snow |
|---|---:|---:|---:|---:|---:|
| B0 | 25.35 | 25.42 | 11.18 | 32.74 | 25.08 |
| B1 exact (chính) | 28.79 | 26.89 | 14.12 | 36.89 | 28.40 |
| B1 momentum (độ nhạy) | 29.78 | 27.41 | 10.30 | 40.92 | 30.71 |
| B1 pooled1 (độ nhạy) | 24.26 | 19.72 | 9.96 | 34.34 | 25.42 |

Hiệu mIoU (B1 − B0):

| Biến thể | tổng | fog | night | rain | snow |
|---|---:|---:|---:|---:|---:|
| B1 exact (chính) | +3.44 | +1.47 | +2.94 | +4.15 | +3.33 |
| B1 momentum (độ nhạy) | +4.43 | +1.99 | -0.88 | +8.18 | +5.63 |
| B1 pooled1 (độ nhạy) | -1.09 | -5.70 | -1.21 | +1.59 | +0.34 |

IoU từng lớp (tổng, ACDC valid), thứ tự chỉ số lớp; hiệu của exact (chính) cùng hiệu của hai độ nhạy:

| Lớp | B0 | B1 exact | Δ exact | Δ momentum | Δ pooled1 |
|---|---:|---:|---:|---:|---:|
| road | 48.81 | 47.60 | -1.21 | -2.80 | -3.18 |
| sidewalk | 19.83 | 34.44 | +14.62 | +6.85 | +4.36 |
| building | 47.38 | 56.40 | +9.01 | +9.66 | +0.88 |
| wall | 11.96 | 20.97 | +9.01 | +3.78 | +1.76 |
| fence | 11.28 | 16.85 | +5.57 | +5.85 | +2.91 |
| pole | 17.44 | 37.32 | +19.88 | +19.25 | +14.39 |
| traffic light | 33.48 | 45.23 | +11.75 | +14.67 | +6.13 |
| traffic sign | 30.25 | 36.29 | +6.04 | +3.49 | -10.82 |
| vegetation | 61.34 | 64.92 | +3.58 | +2.36 | +1.54 |
| terrain | 40.24 | 37.37 | -2.86 | -0.13 | -18.34 |
| sky | 41.65 | 40.32 | -1.33 | +4.74 | -7.91 |
| person | 14.90 | 4.29 | -10.61 | -9.08 | -10.36 |
| rider | 5.51 | 4.12 | -1.39 | +8.36 | +6.02 |
| car | 35.56 | 41.31 | +5.75 | +11.55 | +2.77 |
| truck | 5.38 | 20.20 | +14.82 | +8.48 | +4.37 |
| bus | 9.53 | 11.27 | +1.73 | -3.88 | -8.02 |
| train | 5.42 | 10.17 | +4.74 | +7.94 | +10.16 |
| motorcycle | 10.00 | 7.55 | -2.46 | +0.35 | -1.58 |
| bicycle | 31.70 | 10.39 | -21.31 | -7.22 | -15.90 |

## 7. Quan sát

Mỗi dòng chỉ nêu số lấy từ bảng ở mục tham chiếu.

- mIoU của B0: Cityscapes val 74.60%, ACDC valid 25.35%, hiệu +49.24 điểm (mục 1).
- Ba lớp có mức giảm lớn nhất (Cityscapes − ACDC, điểm): bus (+69.86), train (+66.49), person (+65.61) (mục 1).
- Không lớp nào có IoU ACDC cao hơn Cityscapes (mục 1).
- mIoU theo điều kiện (B0): cao nhất rain 32.74%, thấp nhất night 11.18% (mục 2).
- Số lớp có IoU < 5% (B0): fog 4 (trong đó 4 có †), night 10 (5 có †), rain 1 (0 có †), snow 2 (1 có †) (mục 5); lớp † có dưới 0,1% điểm ảnh có nhãn của điều kiện (mục 3).
- Cặp nhầm lẫn lớn nhất ở fog (B0): sky → road, 37,647,950 điểm ảnh, 53.50% số điểm ảnh nhãn thật của sky (mục 4).
- Cặp nhầm lẫn lớn nhất ở night (B0): sidewalk → road, 15,832,640 điểm ảnh, 75.05% số điểm ảnh nhãn thật của sidewalk (mục 4).
- Cặp nhầm lẫn lớn nhất ở rain (B0): sky → building, 14,972,562 điểm ảnh, 16.73% số điểm ảnh nhãn thật của sky (mục 4).
- Cặp nhầm lẫn lớn nhất ở snow (B0): sky → building, 18,096,506 điểm ảnh, 40.80% số điểm ảnh nhãn thật của sky (mục 4).
- mIoU tổng B1 − B0 (điểm): exact +3.44, momentum +4.43, pooled1 -1.09 (mục 6).
- mIoU theo điều kiện, B1 exact − B0 (điểm): fog +1.47, night +2.94, rain +4.15, snow +3.33 (mục 6).
- Lớp có IoU tổng thấp hơn B0 ở cả ba biến thể B1: road (exact -1.21, momentum -2.80, pooled1 -3.18), terrain (exact -2.86, momentum -0.13, pooled1 -18.34), person (exact -10.61, momentum -9.08, pooled1 -10.36), bicycle (exact -21.31, momentum -7.22, pooled1 -15.90) (mục 6).
- Ba lớp có IoU tổng tăng nhiều nhất với B1 exact (điểm): pole (+19.88), truck (+14.82), sidewalk (+14.62) (mục 6).

## 8. Hạn chế

- Chưa phân tích nguyên nhân của bất kỳ số nào ở trên; tài liệu chỉ mô tả.
- Số ảnh nhỏ: ACDC valid 402 ảnh (fog 81, night 93, rain 154, snow 74).
- Night trong validation chỉ có một recording (GOPR0351), nên số của night phụ thuộc nhiều vào một cảnh quay.
- Lớp có hỗ trợ nhỏ (†) làm IoU theo điều kiện nhiễu; mIoU theo điều kiện vẫn trung bình trên mọi lớp có TP+FP+FN > 0.
- Mỗi cấu hình một seed cố định và một lần chạy; B0 và B1 tất định trên máy đã chạy, chưa đo trên GPU khác.
- ACDC valid là validation của nhóm (tách từ ACDC train), không phải tập test.
- Cityscapes val và ACDC valid là hai tập khác nhau (số ảnh, phân bố lớp, điều kiện); mức giảm ở mục 1 chỉ là hiệu hai số.
