# P4a — Sequential Synthetic-to-Real Domain Adaptation (curriculum learning)

Tài liệu nội bộ (tiếng Việt), hạ tầng cho P4a. Không sửa `docs/HANDOFF.md`, `docs/HANDOFF_P_to_C.md`,
`docs/protocol.md`, hay bất kỳ file/config/checkpoint của B0/B1/P1/P2/P3. P4a chỉ thêm file mới dưới
`configs/p4/`, `scripts/p4/`, `tests/p4/`, `docs/P4A_PLAN.md`.

**Chỉ P4a, không P4b/P4c.**

## Ý tưởng

3 giai đoạn, học từ dễ (ảnh sạch + thời tiết giả lập) đến khó (ảnh thời tiết thật):

| Stage | Dữ liệu | Augmentation | Loss | Checkpoint khởi tạo |
|---|---|---|---|---|
| 1 | — | — | — | B0 (CoinCheung/BiSeNet pretrained Cityscapes) |
| 2 | Cityscapes train (2975 ảnh, có nhãn, domain NGUỒN) | RandomWeather (fog+night) | CE(main+aux) trên cả 2 view (clean+weather), KHÔNG consistency | Stage 1 (B0) |
| 3 | ACDC train (1198 ảnh, có nhãn thật, domain ĐÍCH) | không | CE(main+aux), 1 view | Stage 2 (checkpoint TỐT NHẤT theo mIoU acdc_valid) |

So sánh mục tiêu: P4a vs B0, P1c, P1a, P1, P2a, P2 (P3 giữ làm pipeline tái dùng, không phải đối tượng so sánh chính ở bước này).

## Hạ tầng đã có (không cần viết thêm code)

- **Stage 2 = chạy đúng 1 lần `configs/p3/train_p3a_weather_noconsistency.yaml`** (đã có, đã overfit-check
  ĐẠT trong phiên làm việc này). Checkpoint của run này dùng CHUNG cho cả báo cáo P3a (ablation riêng của
  P3) và làm input Stage 2 của P4a — không chạy lại để tiết kiệm GPU (quyết định đã xác nhận với B).
- **Eval** mọi checkpoint (Stage 2, Stage 3) bằng `scripts/p1/eval_p1_weather_consistency.py`
  (checkpoint-agnostic, không cần sửa) — xem lệnh ở mục "Trình tự chạy".

## Hạ tầng mới (P4a)

- `configs/p4/train_p4a_stage3_acdc_finetune.yaml` — copy hyperparameter của `configs/p1/train_p1c_finetune_plain.yaml`
  (lr=1e-4, weight_decay=1e-4, batch_size=2, aux_weight=1.0, epochs=20 PLACEHOLDER), khác đúng 1 điểm:
  trường `init_ckpt` (đường dẫn checkpoint Stage 2 đã chọn, điền SAU khi có số liệu Stage 2).
- `scripts/p4/train_p4a_stage3_acdc_finetune.py` — giống hệt `scripts/p1/train_p1c_finetune_plain.py`
  (cùng dataset ACDCDataset, cùng freeze_backbone/n_trainable/ce_main_plus_aux tái dùng từ `scripts/p1/`),
  khác đúng 1 điểm: nạp `ec["init_ckpt"]` thay vì `paths["pretrained_ckpt"]`. Ghi sha256 của CẢ hai
  checkpoint (B0 gốc để đối chiếu, init_ckpt để biết chính xác cái gì được nạp) vào log + metrics.json.
  Có `--overfit-check` (đã smoke-test ĐẠT, tỉ lệ loss 0.038, dùng B0 làm init_ckpt tạm để kiểm cơ chế nạp
  — không phải kết quả Stage 3 thật) và `--max-steps` (đo thời gian/epoch trên dữ liệu thật) giống mọi
  script train khác trong repo.
- `scripts/p4/select_best_stage2_checkpoint.py` — KHÔNG train/eval, chỉ đọc lại các `metrics.json` đã có
  (từ eval acdc_valid của từng checkpoint Stage 2 đã lưu: `model_epoch5.pt`, `model_epoch10.pt`,
  `model_epoch15.pt`, `model_final.pt`), in bảng xếp hạng theo mIoU, chọn checkpoint tốt nhất.
- `tests/p4/` — test logic chọn checkpoint (`pick_best` chọn đúng mIoU cao nhất, từ chối dataset sai) và
  guard `init_ckpt` của Stage 3 (từ chối placeholder `CHUA_CHON`, từ chối file không tồn tại). 6 test, đã
  pass cùng `pytest tests/p1 tests/p3 tests/p4 tests/test_cityscapes_val.py` (71 passed, 1 skipped).

## Trình tự chạy (lệnh bạn tự chạy trên terminal)

### Stage 2 (= P3a, chạy 1 lần)

```
python -X utf8 scripts/p3/train_p3_weather_consistency.py --config configs/p3/train_p3a_weather_noconsistency.yaml --overfit-check
python -X utf8 scripts/p3/train_p3_weather_consistency.py --config configs/p3/train_p3a_weather_noconsistency.yaml --max-steps 30
```

(Đã đo trong phiên này: ~17,1 phút/epoch, VRAM đỉnh ~2,0 GiB. Quyết định số epoch thật trước khi chạy dài — xem phần "Số epoch" dưới.)

```
python -X utf8 scripts/p3/train_p3_weather_consistency.py --config configs/p3/train_p3a_weather_noconsistency.yaml
```

Ghi lại tên thư mục run sinh ra, ví dụ `runs/train_p3a_weather_noconsistency_<ts>/` — có `model_epoch5.pt`,
`model_epoch10.pt`, `model_epoch15.pt`, `model_final.pt` (tuỳ `save_every_epochs`/`epochs` thật).

### Chọn checkpoint Stage 2 tốt nhất

Eval từng checkpoint đã lưu trên acdc_valid:

```
for ck in runs/train_p3a_weather_noconsistency_<ts>/model_epoch*.pt runs/train_p3a_weather_noconsistency_<ts>/model_final.pt; do
  python -X utf8 scripts/p1/eval_p1_weather_consistency.py --config configs/p1/eval_p1_acdc_valid.yaml --dataset acdc_valid --model-ckpt "$ck"
done
```

Rồi chọn checkpoint tốt nhất (tiêu chí: mIoU tổng cao nhất trên acdc_valid):

```
python -X utf8 scripts/p4/select_best_stage2_checkpoint.py --glob "runs/eval_p1_acdc_valid_*/metrics.json" --out runs/p4a_stage2_selection.json
```

Script in ra bảng xếp hạng + checkpoint tốt nhất. Điền đường dẫn đó vào `init_ckpt` trong
`configs/p4/train_p4a_stage3_acdc_finetune.yaml`.

(Khuyến nghị: eval luôn cả `--dataset cityscapes_val` cho checkpoint được chọn, dùng
`configs/p1/eval_p1_cityscapes.yaml`, để có số liệu forgetting của Stage 2 trong báo cáo — không ảnh
hưởng việc chọn checkpoint, chỉ là số liệu bổ sung.)

### Stage 3

Sau khi điền `init_ckpt`:

```
python -X utf8 scripts/p4/train_p4a_stage3_acdc_finetune.py --config configs/p4/train_p4a_stage3_acdc_finetune.yaml --overfit-check
python -X utf8 scripts/p4/train_p4a_stage3_acdc_finetune.py --config configs/p4/train_p4a_stage3_acdc_finetune.yaml --max-steps 30
```

Xem log `s/epoch` thật, quyết định số epoch (xem "Số epoch" dưới), sửa `epochs` trong config nếu cần, rồi:

```
python -X utf8 scripts/p4/train_p4a_stage3_acdc_finetune.py --config configs/p4/train_p4a_stage3_acdc_finetune.yaml
```

### Eval Stage 2 (checkpoint đã chọn) và Stage 3 (checkpoint cuối)

```
python -X utf8 scripts/p1/eval_p1_weather_consistency.py --config configs/p1/eval_p1_acdc_valid.yaml --dataset acdc_valid --model-ckpt <checkpoint>
python -X utf8 scripts/p1/eval_p1_weather_consistency.py --config configs/p1/eval_p1_cityscapes.yaml --dataset cityscapes_val --model-ckpt <checkpoint>
```

Chạy cho cả checkpoint Stage 2 đã chọn và checkpoint Stage 3 cuối cùng (`model_final.pt` của
`train_p4a_stage3_acdc_finetune.py`) — 4 lệnh eval tổng cộng. Không chạy ACDC test/val chính thức (406 ảnh)
ở bước này, giữ đến đánh giá cuối cùng cho mọi phương pháp.

## Số epoch

`epochs: 20` ở cả 2 config (P3a cho Stage 2, P4a Stage 3) là GIÁ TRỊ BAN ĐẦU, giống mọi method khác trong
repo — chưa tune. Luôn chạy `--overfit-check` rồi `--max-steps 30` trước, đọc `s/epoch` đo được, rồi tự
quyết định số epoch thật cho lần chạy dài (sửa trực tiếp trong YAML) trước khi chạy không có `--max-steps`.
Thời gian đã đo trong phiên này trên RTX 3050 Laptop (4 GiB):

| Run | s/epoch | VRAM đỉnh |
|---|---|---|
| P3a / P4a Stage 2 (2 view, weather) | ~1024 (~17,1 phút) | ~2,0 GiB |
| P4a Stage 3 (1 view, ACDC, đo bằng B0 làm init_ckpt tạm — Stage 3 thật có thể nhanh/chậm khác chút do khởi tạo khác, nên vẫn cần đo lại bằng `--max-steps` sau khi có init_ckpt thật) | chưa đo với init_ckpt thật | ~1,0–2,0 GiB (ước lượng, giống P1c) |

## Ghi lại cho ablation (bắt buộc, theo yêu cầu đề bài)

Mỗi `metrics.json` của Stage 2/Stage 3 (sinh bởi `start_run`) đã có sẵn: `n_steps`, `steps_per_epoch`,
`epochs`, `batch_size`, `max_allocated_gib`, `max_reserved_gib`, sha256 của checkpoint nạp vào và checkpoint
sinh ra. Không cần ghi thêm tay — chỉ cần giữ lại các thư mục `runs/train_p3a_weather_noconsistency_<ts>/`
và `runs/train_p4a_stage3_acdc_finetune_<ts>/` (không xoá) để C dùng khi viết phần ablation/so sánh.
