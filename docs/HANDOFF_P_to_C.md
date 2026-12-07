# HANDOFF tạm thời: B (phương pháp P) -> C (ablation, báo cáo)

Bản tạm, sẽ bổ sung khi có số liệu P3. Không sửa `docs/HANDOFF.md` (của A) — xem file đó cho định dạng
`metrics.json`, quy ước so sánh, và bảng baseline B0/B1.

## 1. Có gì để dùng ngay

Toàn bộ checkpoint + eval dưới đây đã chạy xong, một seed (42), eval trên GPU RTX 3050 (xem `runtime`
trong từng `metrics.json` để biết chi tiết). Dùng `scripts/p1/eval_p1_weather_consistency.py` (không
phải `scripts/eval_model.py` của A — script đó hiện chỉ nạp `bn_stats`, chưa nạp tham số đã train) nếu
cần chạy lại hoặc eval thêm checkpoint khác.

### Bảng ablation: ACDC-valid (402 ảnh) + Cityscapes-val (500 ảnh, giữ chất lượng nguồn)

mIoU (%), 19 lớp:

| Method | ACDC tổng | fog | night | rain | snow | ACDC pixel_acc | **Cityscapes-val** |
|---|---|---|---|---|---|---|---|
| B0 (gốc, source-only) | 25,35 | 25,42 | 11,18 | 32,74 | 25,08 | 60,50 | **74,60** |
| P1c (finetune ACDC, không aug) | 35,65 | 39,02 | 18,16 | 40,86 | 37,84 | 83,23 | **53,17** |
| P1a (+ RandomWeather, không consistency) | 36,43 | 40,07 | 18,34 | 41,35 | 37,51 | 81,96 | **55,01** |
| P1 (+ RandomWeather + consistency) | 36,38 | 40,16 | 18,33 | 41,26 | 37,55 | 82,00 | **54,77** |
| P2a (+ ConditionAwareWeather, không consistency) | 36,84 | 40,59 | 19,34 | 41,61 | 39,39 | 82,39 | **58,32** |
| P2 (+ ConditionAwareWeather + consistency) | 36,81 | 40,52 | 19,33 | 41,57 | 39,40 | 82,36 | **58,30** |

Nguồn: `runs/eval_b0_acdc_valid_20261203_202242`, `runs/eval_b0_cityscapes_20261203_201719`,
`runs/eval_p1_acdc_valid_2026120{5,6}_*` (6 lần chạy, 1 cho mỗi dòng), `runs/eval_p1_cityscapes_2026120{3,6}_*`
(6 lần chạy). Checkpoint train tương ứng: `runs/train_p1c_finetune_plain_20261205_140019`,
`train_p1a_weather_noconsistency_20261205_145939`, `train_p1_weather_consistency_20261205_185121`,
`train_p2a_condition_aware_noconsistency_20261205_205636`, `train_p2_condition_aware_20261206_082206`.

Đọc bảng:
- Mọi method P đều cải thiện ~+11 điểm mIoU so với B0 trên ACDC, nhưng **chênh lệch giữa các biến thể P
  chỉ ~0,4–1,2 điểm** — nằm trong khoảng nhiễu run-to-run (1 seed/run). Chưa đủ bằng chứng để khẳng định
  ConditionAwareWeather hay consistency loss có tác dụng thật; cần ablation nhiều seed hơn nếu muốn kết
  luận chắc.
- **Night luôn là điều kiện yếu nhất** (~18–19% ở mọi method P, so với B0 chỉ 11%) — cải thiện tuyệt đối
  thấp nhất trong 4 điều kiện dù là điều kiện cải thiện tương đối nhiều nhất.
- **Cityscapes-val giảm mạnh so với B0 (74,60%) ở mọi method P** (53–58%, mất 16–21 điểm) — xem mục 2.

## 2. Vì sao có cả P1/P2 VÀ sắp có P3 (quan trọng cho phần Method/Limitation của báo cáo)

Khi rà lại code, phát hiện **P1/P2 (bảng trên) không đúng ý tưởng gốc** trong `CLAUDE.md`/`TASKS.md`
(Người B Hướng 1): thay vì augment domain NGUỒN (Cityscapes, sạch) bằng weather giả lập rồi ép
consistency, code thực tế **finetune có giám sát trên ACDC train (domain ĐÍCH, có nhãn thật)** —
`splits/acdc_train.txt`, CE trực tiếp trên nhãn ACDC — rồi augment lên chính ảnh ACDC đó (đã có thời
tiết thật sẵn). Hệ quả:
- Đây gần với "supervised fine-tuning trên target" hơn là "domain-shift adaptation" đúng nghĩa — khó
  biện minh là đóng góp model-level cho domain-shift theo đúng tinh thần đề bài (`spec.pdf`: giữ
  domain/test chưa thấy trong lúc train/tune).
- **Giải thích hợp lý cho cột Cityscapes-val ở mục 1**: vì train chỉ trên ACDC (batch toàn ảnh ACDC,
  không có ảnh/loss nào neo lại Cityscapes), phần `model.bga + model.head` (2,65M tham số, không bị
  freeze) bị kéo lệch khỏi phân phối Cityscapes — forgetting rõ rệt, tăng dần theo số lần augmentation
  "mạnh" hơn (P1c forget nhiều nhất về tỉ lệ cải thiện ACDC/mất Cityscapes thấp nhất; P2/P2a mất nhiều
  Cityscapes nhất nhưng cũng được ACDC cao nhất — có vẻ như có đánh đổi hệ thống, không phải ngẫu nhiên).

**Quyết định** (đã xác nhận với B): giữ nguyên toàn bộ code/checkpoint/kết quả P1/P2 ở trên làm đối
chứng, **không xoá, không sửa**. Thêm một họ method mới, **P3**, đúng ý tưởng gốc: train HOÀN TOÀN trên
Cityscapes train (2975 ảnh, có nhãn), KHÔNG dùng bất kỳ ảnh/nhãn ACDC nào lúc train — ACDC chỉ dùng để
eval, giữ đúng vai trò "domain chưa thấy". 3 biến thể, cùng cấu trúc ablation P1c/P1a/P1:
- **P3c**: finetune Cityscapes thường, không augmentation (đối chứng).
- **P3a**: + RandomWeather (fog/night), không consistency.
- **P3b**: + RandomWeather + consistency loss (MSE) — đóng góp chính của hướng P3.

Không có biến thể ConditionAware cho P3 (lớp đó chỉ có ý nghĩa khi ảnh gốc đã có thời tiết thật cần
tránh chồng lên — Cityscapes train là ảnh sạch).

## 3. P3 — CHƯA có số liệu (phần cần bổ sung sau)

Code đã viết xong và đã kiểm (không phải giả định):
- `scripts/make_cityscapes_train_list.py` → `splits/cityscapes_train.txt` (2975 ảnh, đã sinh và kiểm khớp `data_lists/`).
- `src/data/cityscapes_train.py` (`CityscapesTrain`), `src/data/p3/cityscapes_weather_consistency_dataset.py` (`CityscapesWeatherConsistencyDataset`).
- `scripts/p3/train_p3c_finetune_plain.py`, `scripts/p3/train_p3_weather_consistency.py` (dùng chung cho P3a/P3b qua config).
- `configs/p3/train_p3c_finetune_plain.yaml`, `train_p3a_weather_noconsistency.yaml`, `train_p3b_weather_consistency.yaml`.
- `tests/p3/` — pass (`pytest tests/p3 tests/test_cityscapes_val.py tests/p1 -q` → 64 passed, 2 skipped [skip = cần dữ liệu thật trên đĩa, không phải lỗi]).
- Đã smoke-test end-to-end với model + checkpoint pretrained thật (forward/backward/optimizer step), không chỉ unit test.

**Nghẽn duy nhất: Cityscapes train (ảnh+nhãn, 2975 ảnh) chưa có trên đĩa** — máy hiện chỉ có
`leftImg8bit/val` + `gtFine/val` (dùng cho B0/Cityscapes-val ở trên). Cần tải từ
cityscapes-dataset.com (cần tài khoản đăng nhập), giải nén vào `data/cityscapes/leftImg8bit/train/` +
`gtFine/train/`. Sau khi có dữ liệu: `--check-root` → `--overfit-check` → `--max-steps` đo thời gian →
train đầy đủ → eval bằng đúng `scripts/p1/eval_p1_weather_consistency.py` (checkpoint-agnostic, dùng lại
được cho P3, không cần script eval riêng). Chi tiết đầy đủ (từng file, lý do thiết kế) xem
`C:\Users\ACER\.claude\plans\cho-t-i-h-i-p1a-rippling-moth.md` nếu cần, hoặc hỏi B.

Khi có số P3b, bảng ở mục 1 sẽ thêm 3 dòng và đây mới là so sánh "đúng" cho phần Method chính của báo
cáo (P1/P2 giữ lại như một ablation phụ / bài học thiết kế, không phải kết quả chính).

## 4. Hạn chế đã biết (ghi vào báo cáo, không giấu)

- FogAug không có depth map → sương đồng nhất, không đậm dần theo khoảng cách như sương thật (`src/data/p1/weather_aug.py`).
- Night chỉ có 1 recording trong ACDC-valid (ghi trong `docs/HANDOFF.md` mục 6) → mIoU night rất phụ thuộc một cảnh, dù ở mọi method P đều là điều kiện yếu nhất.
- Mọi số ở mục 1 là 1 lần chạy / 1 seed (42) — chưa có khoảng tin cậy; chênh lệch nhỏ giữa các biến thể P (<1,2 điểm) nên được coi là nhiễu cho tới khi có nhiều seed hơn.
- P1/P2 train trên ACDC train — không phải test set (đã tách `acdc_train`/`acdc_valid`/`acdc_test_clean`), nhưng vẫn không phải domain "chưa thấy" theo đúng nghĩa domain-shift; xem mục 2.
