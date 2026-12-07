# HANDOFF CUỐI CÙNG: tổng hợp B0 → P6, bàn giao cho C viết báo cáo

Tài liệu nội bộ (tiếng Việt). Tổng hợp TOÀN BỘ method đã train/eval của dự án (B0 → P6) thành MỘT bảng
duy nhất, từ các `docs/HANDOFF*.md` riêng lẻ (A: `HANDOFF.md`/`FINDINGS_B0.md`; P1-P3:
`HANDOFF_P_to_C.md`; P4a: `HANDOFF_P4_to_C.md`; P5: `HANDOFF_P5_to_C.md`; P6: `HANDOFF_P6_to_C.md`).
File này KHÔNG thay thế các file trên (giữ nguyên làm nguồn chi tiết/trace), chỉ gộp lại để C có một
điểm bắt đầu duy nhất. **Đây là trạng thái CUỐI CÙNG của dự án — không còn method/thí nghiệm train nào
đang chờ.**

## 1. Bảng tổng hợp — mọi method, 1 bảng

mIoU (%), 19 lớp, `acdc_valid` (402 ảnh: fog 81, night 93, rain 154, snow 74) + `cityscapes_val` (500
ảnh, đo catastrophic forgetting). Checkpoint ghi là checkpoint ĐƯỢC CHỌN của method đó (tiêu chí: mIoU
acdc_valid cao nhất trong các checkpoint đã lưu, không nhìn test set). "—" = chưa eval (không bắt buộc
cho kết luận chính của method đó). Mọi số là 1 lần chạy / 1 seed (42), RTX 3050 (Ti) Laptop 4 GiB.

| # | Method | Train trên | ACDC tổng | fog | night | rain | snow | ACDC pixel_acc | **Cityscapes-val** |
|---|---|---|---|---|---|---|---|---|---|
| 0 | **B0** (BiSeNetV2 gốc, source-only) | Cityscapes (checkpoint công khai) | 25,35 | 25,42 | 11,18 | 32,74 | 25,08 | 60,50 | **74,60** |
| 1a | B1 AdaBN exact (chính, KHÔNG train tham số) | — (chỉ nạp lại BN stats từ 300 ảnh ACDC) | 28,79 | 26,89 | 14,12 | 36,89 | 28,40 | 63,94 | — |
| 1b | B1 AdaBN momentum (độ nhạy) | nt | 29,78 | 27,41 | 10,30 | 40,92 | 30,71 | 64,23 | — |
| 1c | B1 AdaBN pooled1 (độ nhạy) | nt | 24,26 | 19,72 | 9,96 | 34,34 | 25,42 | 58,15 | — |
| 2a | P1c (finetune thẳng ACDC train, không aug) | ACDC train (có nhãn) | 35,65 | 39,02 | 18,16 | 40,86 | 37,84 | 83,23 | 53,17 |
| 2b | P1a (+RandomWeather, không consistency) | nt | 36,43 | 40,07 | 18,34 | 41,35 | 37,51 | 81,96 | 55,01 |
| 2c | P1 (+RandomWeather+consistency MSE) | nt | 36,38 | 40,16 | 18,33 | 41,26 | 37,55 | 82,00 | 54,77 |
| 2d | P2a (+ConditionAwareWeather, không consistency) | nt | 36,84 | 40,59 | 19,34 | 41,61 | 39,39 | 82,39 | 58,32 |
| 2e | P2 (+ConditionAwareWeather+consistency) | nt | 36,81 | 40,52 | 19,33 | 41,57 | 39,40 | 82,36 | 58,30 |
| 3 | P3a = P4a Stage 2 (RandomWeather trên Cityscapes SẠCH, không nhãn ACDC) | Cityscapes train + weather giả lập | 26,67 | — | — | — | — | 70,45 | — |
| 4 | **P4a** Stage 3 (fine-tune P3a trên ACDC thật, backbone đóng băng hoàn toàn) | ACDC train (từ checkpoint P3a) | 37,95 | 41,25 | 16,11 | 45,05 | 40,52 | 81,91 | 60,53 |
| 5a | **P5-20** (= P4a + mở Semantic Branch trainable, 20 epoch) | nt (từ CÙNG checkpoint P3a) | 49,35 | 48,76 | 28,25 | 55,34 | 49,94 | 89,04 | 61,14 |
| 5b | P5-40 (giống P5-20, train thêm tới 40 epoch — tham chiếu, KHÔNG cùng budget) | nt | 51,36 | 51,60 | 31,54 | 57,27 | 50,69 | 89,61 | 58,97 |
| 6 | **P6** (= P5-20 + đổi loss đầu chính CE→HyperUL) | nt | 49,13 | 48,93 | 28,52 | 54,94 | 49,28 | 89,11 | 61,16 |

**Khuyến nghị kết quả "chính" cho báo cáo: P5-20 (dòng 5a)** — cải thiện lớn nhất ACDC (+24,0 điểm so
với B0, +11,4 so với P4a) MÀ KHÔNG đánh đổi Cityscapes (61,14, còn cao hơn cả P4a). P5-40 và P6 là 2
ablation bổ sung quan trọng (trục "số epoch" và trục "hàm loss"), không phải kết quả chính thay thế.

## 2. Câu chuyện tổng thể (dùng cho phần Method/Results của báo cáo)

1. **B0 → domain gap rất lớn**: Cityscapes 74,60 vs ACDC 25,35 (−49,2 điểm), night tệ nhất (11,18).
   Nguyên nhân mô tả ở `docs/FINDINGS_B0.md` (không phân tích nhân quả, chỉ số liệu): 3 lớp giảm nhiều
   nhất khi chuyển domain là `bus` (+69,9 điểm giảm), `train` (+66,5), `person` (+65,6).
2. **B1 (AdaBN, KHÔNG train tham số nào)** — chỉ nạp lại thống kê BatchNorm từ ảnh ACDC (không nhãn,
   không gradient): +3,4 điểm ACDC với chi phí ~0. Baseline rẻ, dùng làm "sàn" để các method có train
   phải vượt qua.
3. **P1/P2 (finetune TRỰC TIẾP trên ACDC train có nhãn + augmentation thời tiết giả lập + consistency)**
   — cải thiện ACDC mạnh (+11 điểm so với B0) nhưng **catastrophic forgetting nặng** trên Cityscapes
   (mất 16-21 điểm, còn 53-58). Phát hiện khi rà lại (xem `docs/HANDOFF_P_to_C.md` mục 2): đây gần với
   "supervised fine-tuning trên target" hơn là domain-shift đúng nghĩa (train trực tiếp trên ảnh+nhãn
   ACDC) — giữ lại làm đối chứng/bài học thiết kế, KHÔNG xoá, nhưng không dùng làm kết quả chính.
4. **P3/P4a (curriculum 2 giai đoạn, đúng tinh thần domain-shift)**: Stage 2 (P3a) chỉ học weather giả
   lập trên Cityscapes SẠCH (không đụng ACDC) — tự nó gần như không giúp gì (26,67, thua cả B1 không
   train). Nhưng dùng P3a làm điểm khởi tạo rồi fine-tune tiếp trên ACDC thật ở Stage 3 (P4a, backbone
   đóng băng hoàn toàn, chỉ BGA+head+aux trainable) cho kết quả TỐT HƠN fine-tune thẳng từ B0 (37,95 so
   với P1c 35,65) **VÀ** giữ Cityscapes tốt hơn hẳn P1/P2 (60,53 so với 53-58) — ủng hộ giả thuyết
   "làm quen thời tiết giả trước, học thời tiết thật sau" + "đóng băng backbone giảm forgetting".
5. **P5 (mở thêm Semantic Branch trainable so với P4a)** — đóng góp CHÍNH của dự án. Mở ĐÚNG MỘT phần
   nữa của backbone (Semantic Branch, không phải Detail Branch) để trainable, giữ BN running stats
   đông cứng ở cả 2 nhánh: ACDC tăng vọt +11,4 điểm so với P4a (37,95→49,35), night cải thiện tương đối
   NHIỀU NHẤT trong 4 điều kiện (+75%, 16,11→28,25) — ĐÚNG câu hỏi nghiên cứu ban đầu ("đóng băng cả
   backbone có hạn chế thích nghi, đặc biệt ở night, không?" → CÓ). Bất ngờ tích cực: KHÔNG đánh đổi
   forgetting ở mốc 20 epoch (Cityscapes 61,14, còn nhích hơn P4a). Train thêm tới 40 epoch (P5-40) cho
   ACDC cao hơn nữa (51,36) nhưng trade-off forgetting QUAY LẠI (Cityscapes rơi xuống 58,97, dưới cả
   P4a) — tức "không đánh đổi forgetting" chỉ đúng ở mốc 20 epoch, không phải thuộc tính cố định của P5.
6. **P6 (P5-20 + HyperUL, ablation trục "hàm loss")** — kiểm tra liệu đổi CE sang loss có trọng số
   uncertainty (hyperbolic) có cải thiện thêm trên nền P5 không. Kết quả: KHÔNG — gần như hoà tuyệt đối
   với P5-20 trên mọi trục (ACDC −0,22, night +0,27, Cityscapes +0,02, không có xu hướng cải thiện lớp
   hiếm). Kết quả âm hợp lệ, báo cáo trung thực (xem `docs/HANDOFF_P6_to_C.md` mục 4 để phân tích chi
   tiết và hạn chế — chỉ test nhánh soft-weighting `h_r=1.0`, chưa test OHUEM).

## 3. Trả lời câu hỏi nghiên cứu chính (CLAUDE.md §8, tổng hợp qua mọi method liên quan)

| Câu hỏi | Trả lời | Method cho bằng chứng |
|---|---|---|
| Đóng băng cả backbone có hạn chế domain adaptation, đặc biệt ở night? | **CÓ** — mở Semantic Branch (P5) cải thiện night +75% tương đối so với đóng băng hoàn toàn (P4a) | P4a vs P5-20 |
| Curriculum (học weather giả trên nguồn trước) có giúp hơn finetune thẳng trên đích? | **CÓ, có điều kiện** — P4a (37,95, ít forgetting) > P1c (35,65, forgetting nặng) nếu tính cả 2 trục; chỉ tính ACDC đơn thuần thì P1/P2 gần ngang P4a | P1c/P2a vs P4a |
| Mở Semantic Branch có đánh đổi catastrophic forgetting không? | **CÓ ĐIỀU KIỆN theo epoch** — KHÔNG ở 20 epoch (P5-20), CÓ ở 40 epoch (P5-40) — là một trade-off theo thời gian train, không phải thuộc tính cố định | P5-20 vs P5-40 |
| HyperUL (uncertainty-weighted loss) có cải thiện thêm trên nền tốt nhất (P5) không? | **KHÔNG** (ở cấu hình `h_r=1.0` đã thử) — kết quả âm, trong biên độ nhiễu 1-seed | P5-20 vs P6 |

## 4. Hạn chế chung cần ghi vào báo cáo (tổng hợp, không giấu)

- **Mọi số liệu: 1 lần chạy / 1 seed (42)** trên toàn bộ 13 cấu hình (B0/B1×3/P1×3/P2×2/P3a/P4a/P5×2/P6)
  — không có khoảng tin cậy nào. Chênh lệch dưới ~1-1,5 điểm mIoU (ví dụ P1 vs P1a vs P1c, hoặc P6 vs
  P5-20) nên được coi là nhiễu run-to-run, KHÔNG phải bằng chứng chắc chắn về hướng tác động.
- **Tiêu chí chọn checkpoint** (mIoU acdc_valid cao nhất) áp dụng NHẤT QUÁN cho mọi method có nhiều
  checkpoint (P3a, P4a, P5, P6) — đã "nhìn" acdc_valid trước khi chọn, không phải test set, nhưng không
  trung lập hoàn toàn. Ghi rõ trong Method.
- **Tập test chính thức (ACDC val 406 ảnh) CHƯA được chạy cho bất kỳ method nào** — toàn bộ bảng trên
  dùng `acdc_valid` (dùng để chọn cấu hình) theo đúng giao thức (`docs/protocol.md`). Chạy test chỉ MỘT
  LẦN ở giai đoạn cuối cùng (trước khi nộp báo cáo), cho method được chọn là kết quả chính (khuyến nghị
  P5-20) VÀ các đối chứng chính (B0, P4a) — không chạy test cho MỌI biến thể (P1a/P1c/P2a/B1 momentum...)
  để tránh multiple-testing trên test set.
- **Night chỉ có 1 recording trong acdc_valid** (GOPR0351, `docs/HANDOFF.md` mục 6) — mIoU night rất
  phụ thuộc một cảnh quay, dù đây là điều kiện được nhấn mạnh nhiều trong câu chuyện P4a→P5.
- **P1/P2 train trực tiếp trên ACDC train (có nhãn)** — không phải test set, nhưng là một lệch hướng so
  với ý tưởng domain-shift gốc; giữ lại làm đối chứng/bài học thiết kế (mục 2.3 trên), không phải kết
  quả chính.
- **P6 chỉ test nhánh soft-weighting của HyperUL** (`h_r=1.0`), chưa test nhánh OHUEM pruning cứng
  (`h_r<1`) — "HyperUL không cải thiện" chỉ đúng trong phạm vi cấu hình đã thử.
- **So sánh P5-40/P6 không cùng trục** — P5-40 khác P5-20 ở số epoch (không phải kiểm soát cùng budget
  với P6), P6 so sánh có kiểm soát CHỈ với P5-20. Không gộp 3 method này thành "một đường cong" khi diễn
  giải, trừ khi nói rõ trục nào đang so sánh ở đâu.
- Mọi số đo thời gian/VRAM là trên RTX 3050 (Ti) Laptop 4 GiB — không đại diện cho GPU khác (xem
  `docs/HANDOFF.md` mục 9 cho lưu ý Colab T4, mới chỉ kiểm B0).

## 5. Checkpoint + nguồn số liệu cho từng dòng (để C truy lại khi cần)

| Method | Checkpoint được chọn | metrics.json (acdc_valid) | metrics.json (cityscapes_val) |
|---|---|---|---|
| B0 | checkpoint công khai (`pretrained/model_final_v2_city.pth`) | `runs/eval_b0_acdc_valid_20261128_134751/metrics.json` | `runs/eval_b0_cityscapes_20261128_134931/metrics.json` |
| B1 exact | `runs/bn_stats/...` (xem `docs/HANDOFF.md` mục 6) | `runs/eval_b1x_adabn_exact_acdc_valid_20261128_202202/metrics.json` | — |
| P1c/P1a/P1 | `runs/train_p1c_finetune_plain_20261205_140019/`, `train_p1a_weather_noconsistency_20261205_145939/`, `train_p1_weather_consistency_20261205_185121/` | `docs/HANDOFF_P_to_C.md` mục 1 | nt |
| P2a/P2 | `train_p2a_condition_aware_noconsistency_20261205_205636/`, `train_p2_condition_aware_20261206_082206/` | nt | nt |
| P3a | `runs/train_p3a_weather_noconsistency_20261206_201633/model_epoch10.pt` | `docs/HANDOFF_P4_to_C.md` mục 3 | — |
| P4a | `runs/train_p4a_stage3_acdc_finetune_20261207_085832/model_epoch15.pt` | nt | `runs/eval_p1_cityscapes_20261207_095851/metrics.json` |
| P5-20 | `runs/train_p5_semantic_unfreeze_20261207_125017/model_final.pt` | `runs/p5_selection.json` | `runs/eval_p1_cityscapes_20261207_140417/metrics.json` |
| P5-40 | `runs/train_p5_semantic_unfreeze_20261207_142148/model_final.pt` | `docs/HANDOFF_P5_to_C.md` mục 2b | `runs/eval_p1_cityscapes_20261207_190253/metrics.json` |
| P6 | `runs/train_p6_hyperul_20261207_192458/model_final.pt` | `runs/p6_selection.json` | `runs/eval_p1_cityscapes_20261207_205416/metrics.json` |

## 6. Đánh giá CUỐI CÙNG trên ACDC val CHÍNH THỨC (406 ảnh) — ĐÃ CHẠY, 2026-12-07

**Phân biệt thuật ngữ (quan trọng, dùng xuyên suốt mục này):**
- **"ACDC validation set chính thức" (406 ảnh)** = split `val` gốc của ACDC (có nhãn công khai, tải
  cùng lúc với `train`). Đây là tập mà TOÀN BỘ tài liệu nội bộ của nhóm (`docs/protocol.md`, các
  `HANDOFF_*.md` trước đây) gọi là **"test"** — vì nhóm luôn giữ nó tách biệt, chỉ chạy MỘT LẦN ở cuối.
  KHÔNG liên quan gì đến `splits/acdc_valid.txt` (402 ảnh, validation NỘI BỘ của nhóm, tách từ ACDC
  *train*, dùng suốt dự án để chọn cấu hình/checkpoint).
- **ACDC benchmark test set chính thức (2.000 ảnh, không có nhãn công khai, chỉ nộp qua hệ thống
  benchmark online)**: dự án **KHÔNG đánh giá** trên tập này ở bất kỳ đâu trong toàn bộ quá trình —
  không có nhãn offline để tính mIoU, và việc nộp lên benchmark online nằm ngoài phạm vi dự án. Mọi chữ
  "test"/"val" trong tài liệu của nhóm KHÔNG đề cập đến tập 2.000 ảnh này.

**Checkpoint đánh giá**: ĐÚNG 5 checkpoint đã được chọn TỪ TRƯỚC (mục 5), dựa hoàn toàn trên
`acdc_valid.txt` nội bộ — KHÔNG chọn lại, KHÔNG train lại, KHÔNG tinh chỉnh hyperparameter sau khi thấy
số liệu ở mục này. **P5-20 vẫn là method chính được đề xuất** (đã chọn trước khi chạm vào tập 406 ảnh
này). Cùng cấu hình đánh giá cho cả 5 (single-scale, không flip, batch 1, fp32, `eval_size=native`,
cùng `scripts/p1/eval_p1_weather_consistency.py --allow-test`, B0 chạy qua ĐÚNG script này bằng cách
truyền `--model-ckpt pretrained/model_final_v2_city.pth` để cùng pipeline với 4 checkpoint khác).

**Verify KHÔNG trùng dữ liệu** (`scripts/make_acdc_official_val_list.py`): 0 ảnh trùng đường dẫn giữa
406-ảnh-val-chính-thức và `splits/acdc_train.txt`/`splits/acdc_valid.txt` (tách biệt hoàn toàn ở cấp
thư mục gốc ACDC, `train/` so với `val/`). Ghi nhận minh bạch: 139/406 ảnh val chính thức CÙNG ID lần
quay (scene) với `acdc_train.txt` — đã biết và tài liệu hoá từ trước (`splits/acdc_split_summary.md`,
lý do `acdc_test_clean.txt` chỉ giữ 267/406 ảnh "sạch scene"); đây KHÔNG phải rò rỉ ảnh (không ảnh nào
trùng lặp giữa các tập), chỉ là 2 ảnh khác nhau từ cùng một đoạn video lái xe.

### 6.1 Bảng tổng — mIoU (%), pixel_acc (%), cải thiện so với B0

| Method | mIoU | pixel_acc | Δ mIoU vs B0 |
|---|---:|---:|---:|
| B0 | 24,71 | 59,22 | — |
| P4a | 36,88 | 80,15 | +12,17 |
| **P5-20 (chính)** | **48,28** | **87,04** | **+23,57** |
| P5-40 (tham chiếu) | 50,35 | 87,87 | +25,64 |
| P6 | 48,51 | 87,13 | +23,80 |

### 6.2 Theo điều kiện — mIoU (%)

| Method | fog | night | rain | snow |
|---|---:|---:|---:|---:|
| B0 | 39,24 | 9,97 | 29,54 | 21,04 |
| P4a | 50,83 | 18,43 | 41,95 | 38,90 |
| **P5-20** | **58,95** | **32,76** | **51,47** | **49,45** |
| P5-40 | 62,92 | 34,23 | 54,65 | 51,29 |
| P6 | 58,72 | 32,83 | 51,95 | 49,93 |

Δ night vs B0: P4a +8,46; P5-20 **+22,79**; P5-40 +24,26; P6 +22,86 — cùng xu hướng "cải thiện night
lớn nhất" đã thấy trên `acdc_valid` nội bộ, nay được xác nhận trên tập giữ lại hoàn toàn chưa từng
chạm tới trong suốt dự án.

### 6.3 Per-class IoU (%, 19 lớp)

| Lớp | B0 | P4a | P5-20 | P5-40 | P6 |
|---|---:|---:|---:|---:|---:|
| road | 49,71 | 67,84 | 84,96 | 84,57 | 85,04 |
| sidewalk | 24,52 | 33,00 | 55,41 | 54,85 | 55,47 |
| building | 39,91 | 61,50 | 74,68 | 77,53 | 74,85 |
| wall | 12,41 | 14,92 | 31,55 | 37,10 | 32,68 |
| fence | 9,76 | 12,95 | 21,29 | 25,99 | 21,50 |
| pole | 18,76 | 41,32 | 47,71 | 49,77 | 47,40 |
| traffic light | 30,29 | 49,07 | 60,27 | 60,27 | 60,11 |
| traffic sign | 31,41 | 40,12 | 48,14 | 49,54 | 48,14 |
| vegetation | 63,43 | 72,31 | 77,82 | 79,97 | 78,22 |
| terrain | 29,34 | 31,80 | 33,28 | 34,51 | 34,13 |
| sky | 33,43 | 83,20 | 89,18 | 90,21 | 89,27 |
| person | 19,65 | 26,77 | 45,12 | 41,07 | 43,66 |
| rider | 13,36 | 11,40 | 9,93 | 12,90 | 10,86 |
| car | 35,26 | 67,40 | 78,43 | 80,19 | 78,31 |
| truck | 5,29 | 8,67 | 29,56 | 28,90 | 30,11 |
| bus | 24,64 | 33,40 | 49,49 | 60,79 | 49,09 |
| train | 9,48 | 33,13 | 53,85 | 54,87 | 54,91 |
| motorcycle | 9,54 | 0,76 | 5,71 | 8,13 | 7,01 |
| bicycle | 9,33 | 11,16 | 20,94 | 25,44 | 20,88 |

### 6.4 Đọc kết quả — xác nhận trên tập giữ lại hoàn toàn, không có dấu hiệu overfit vào acdc_valid nội bộ

- **Mọi xu hướng chính quan sát được trên `acdc_valid` (402 ảnh, nội bộ) đều LẶP LẠI trên tập 406 ảnh
  CHÍNH THỨC**: thứ hạng method giống nhau tuyệt đối (B0 < P4a < P6 ≈ P5-20 < P5-40), night vẫn là điều
  kiện cải thiện tương đối lớn nhất, P6 vẫn gần như hoà với P5-20 (48,51 so với 48,28, +0,23 điểm — cùng
  biên độ nhiễu như trên acdc_valid, +0,23 so với -0,22 ở acdc_valid: hai dấu khác nhau giữa 2 tập cho
  CÙNG một cặp method càng củng cố kết luận "hoà trong nhiễu", không phải "P6 thắng" hay "P6 thua" một
  cách hệ thống). Đây là bằng chứng mạnh rằng tiêu chí chọn checkpoint/method dựa trên `acdc_valid` KHÔNG
  bị overfit vào tập validation nội bộ — kết quả generalize sang dữ liệu chưa từng được dùng để ra quyết
  định nào trong suốt dự án.
  Riêng `rider` là lớp DUY NHẤT nơi mọi method fine-tune (P4a/P5/P6) đều THẤP HƠN B0 (B0: 13,36 so với
  9,93-12,90 của các method khác) — nhất quán với hỗ trợ (support) rất nhỏ của lớp này trong ACDC (xem
  `docs/FINDINGS_B0.md` mục 3, rider luôn <0,04% điểm ảnh có nhãn mỗi điều kiện), nên IoU của riêng lớp
  này nhiễu cao, không nên diễn giải quá mức thành "fine-tune làm rider tệ hơn một cách có ý nghĩa".
- **mIoU tuyệt đối trên tập 406 ảnh thấp hơn một chút so với acdc_valid 402 ảnh nội bộ** cho mọi method
  (ví dụ P5-20: 48,28 so với 49,35, giảm 1,07 điểm) — khớp kỳ vọng: acdc_valid nội bộ đã được dùng để
  chọn checkpoint (dù không phải test set, có "nhìn" nhẹ), còn 406 ảnh val chính thức hoàn toàn độc lập.
  Mức giảm nhỏ (~1 điểm, nhất quán giữa các method) cho thấy hiện tượng này nhẹ, không phải overfit nặng.

Nguồn: `runs/eval_official_acdc_val406_20261207_{222530,222727,222915,223105,223253}/metrics.json`
(B0/P4a/P5-20/P5-40/P6, theo thứ tự), cấu hình `configs/final/eval_official_acdc_val406.yaml`, danh sách
`splits/acdc_val_official_406.txt` (sinh bởi `scripts/make_acdc_official_val_list.py`).

## 7. Trạng thái: TOÀN BỘ CÔNG VIỆC THỰC NGHIỆM ĐÃ KẾT THÚC

B0 → B1 → P1/P2 (đối chứng) → P3a/P4a (curriculum) → P5-20/P5-40 (đóng góp chính) → P6 (ablation hàm
loss, kết quả âm) → **đánh giá cuối cùng trên ACDC val chính thức (406 ảnh, mục 6)**. Mọi method đã
train + eval đầy đủ trên `acdc_valid` + `cityscapes_val` + (5 method được chọn) tập val chính thức.
**KHÔNG còn thí nghiệm train/tune/chọn checkpoint nào đang chờ — đây là điểm kết của toàn bộ pha thực
nghiệm.** Việc còn lại thuộc về C: viết báo cáo (Springer LNCS) dùng số liệu ở `docs/HANDOFF_FINAL_to_C.md`
làm nguồn chính, và dọn README/codebase để nộp cùng báo cáo. KHÔNG mở thêm method/thí nghiệm train mới.
