# P5 — Curriculum Learning with Semantic Branch Unfreezing

Tài liệu nội bộ (tiếng Việt), hạ tầng cho P5. Không sửa `docs/HANDOFF.md`, `docs/HANDOFF_P_to_C.md`,
`docs/HANDOFF_P4_to_C.md`, `docs/protocol.md`, `docs/P4A_PLAN.md`, hay bất kỳ file/config/checkpoint
của B0/B1/P1/P2/P3/P4a. P5 chỉ thêm file mới dưới `configs/p5/`, `scripts/p5/`, `tests/p5/`,
`docs/P5_PLAN.md`.

## Câu hỏi nghiên cứu

P4a đóng băng TOÀN BỘ backbone (Detail Branch + Semantic Branch), chỉ train BGA + head + aux. Câu hỏi:
đóng băng cả backbone có hạn chế domain adaptation không, đặc biệt ở điều kiện night (B0/P2a/P4a đều có
night IoU thấp nhất, xem bảng ở `docs/HANDOFF_P4_to_C.md` §3)? P5 mở Semantic Branch (nơi chứa đặc
trưng ngữ nghĩa cấp cao, context embedding) cho trainable, giữ Detail Branch (đặc trưng không gian cấp
thấp, không phụ thuộc domain nhiều) đóng băng — kiểm tra mở PHẦN NÀO của backbone, không phải toàn bộ,
có cải thiện ACDC mIoU/night mIoU không, và có tăng catastrophic forgetting trên Cityscapes-val không.

## Quan hệ với P4a

P5 = P4a Stage 3 (script) với MỘT thay đổi duy nhất: chiến lược đóng băng + learning rate. Mọi thứ khác
GIỐNG P4a Stage 3 tuyệt đối: cùng pipeline 3 giai đoạn (Stage 1=B0, Stage 2=P3a epoch10, Stage 3=fine
tune trên ACDC train thật), cùng `init_ckpt` (= checkpoint Stage 2 của P4a, KHÔNG phải checkpoint P4a
Stage 3 cuối cùng), cùng dữ liệu/batch_size/epochs/aux_weight/seed/overfit_check.
`scripts/p5/train_p5_semantic_unfreeze.py:verify_init_ckpt_matches_p4a` đối chiếu sha256 với init_ckpt
khai trong `configs/p4/train_p4a_stage3_acdc_finetune.yaml` lúc chạy và DỪNG nếu lệch — không phụ thuộc
comment tĩnh trong YAML.

KHÔNG chạy lại Stage 1/Stage 2 (tái dùng checkpoint đã có của B/P4a).

## Chiến lược đóng băng (CLAUDE.md §3)

| Thành phần | P4a | P5 |
|---|---|---|
| Detail Branch (`model.detail`) | đóng băng | đóng băng (giống P4a) |
| Semantic Branch (`model.segment`) | đóng băng | **HOÀN TOÀN trainable** |
| BGA (`model.bga`) | trainable | trainable |
| Segmentation Head (`model.head`) | trainable | trainable |
| Auxiliary Heads (`model.aux2/aux3/aux4/aux5_4`) | trainable | trainable |
| BN running stats của backbone (detail + segment) | đông cứng | **đông cứng ở CẢ HAI nhánh** |

Cơ chế (`scripts/p5/train_p5_semantic_unfreeze.py`):

- `freeze_for_p5(model)`: `requires_grad_(False)` cho mọi tham số `model.detail`; `requires_grad_(True)`
  cho mọi tham số `model.segment` (bao gồm affine weight/bias của BatchNorm, mặc định `True` sau khi
  nạp checkpoint — gọi lại cho rõ ràng/an toàn). Sau đó gọi `re_freeze_bn(model)`.
- `re_freeze_bn(model)`: `model.train()` ở top-level (để `model.training=True`, đầu aux hoạt động
  đúng), rồi `.eval()` RIÊNG cho `model.detail` và `model.segment` — đông cứng `running_mean`/
  `running_var` của CẢ HAI nhánh mà KHÔNG đụng `requires_grad`. BatchNorm ở eval mode vẫn backprop
  bình thường qua affine transform (`weight * normalized + bias`) khi `requires_grad=True`, nên
  Semantic Branch vừa đông cứng running stats vừa nhận gradient cho affine — không cần
  `torch.no_grad()`/`detach()`, và forward của Semantic Branch KHÔNG bị tách khỏi đồ thị autograd
  (`model.forward()` gốc của BiSeNetV2 không sửa, gọi thẳng `self.segment(x)`).
  **Phải gọi lại `re_freeze_bn(model)` sau MỖI lần `model.train()` được gọi thêm** (CLAUDE.md §3) vì
  `model.train()` đặt lại `training=True` đệ quy cho MỌI submodule, xoá tác dụng đông cứng BN của
  detail+segment. Script chỉ gọi `model.train()`/`freeze_for_p5` một lần ở lúc khởi tạo nên không có
  nơi nào khác cần gọi lại trong luồng train hiện tại; `tests/p5/` kiểm cả trường hợp gọi
  `model.train()` thêm (mô phỏng vô tình) rồi gọi lại `re_freeze_bn` để phục hồi.

Đã verify bằng unit test (`tests/p5/test_train_p5_semantic_unfreeze.py`, build BiSeNetV2 thật trọng số
ngẫu nhiên, CPU, ảnh nhỏ 64x128):

- `requires_grad` đúng theo nhánh (detail=False, segment/bga/head/aux=True).
- Sau backward: tham số `detail` có `.grad is None`; tham số `segment` có gradient khác 0.
- Sau vài bước `optimizer.step()`: trọng số `segment` THAY ĐỔI; trọng số `detail` KHÔNG đổi;
  `running_mean` của BatchNorm ở CẢ `detail` và `segment` KHÔNG đổi (dù `segment` trainable).
- `model.train()` gọi thêm rồi `re_freeze_bn` phục hồi đúng trạng thái đông cứng.
- 2 optimizer param group đúng lr, không thiếu/thừa tham số (tổng = tổng trainable của model).

## Optimizer — learning rate riêng theo nhóm (CLAUDE.md §4)

`build_param_groups(model, lr_semantic, lr_head)` trả 2 group:

| Group | Tham số | lr |
|---|---|---|
| `semantic` | `model.segment.parameters()` | `1e-5` |
| `bga_head_aux` | `model.bga` + `model.head` + `model.aux2..aux5_4` | `1e-4` (= lr của P4a) |

`model.detail` KHÔNG có trong optimizer (`requires_grad=False` -> không truyền vào
`torch.optim.AdamW`). Giữ tỉ lệ 1:10 giữa 2 group suốt quá trình train (không có scheduler — P4a cũng
không dùng scheduler, lr cố định theo từng group).

## Hạ tầng mới (P5)

- `configs/p5/train_p5_semantic_unfreeze.yaml` — copy cấu trúc từ
  `configs/p4/train_p4a_stage3_acdc_finetune.yaml`, thêm `lr_semantic`/`lr_head` thay cho `lr` đơn, mọi
  hyperparameter khác (batch_size, epochs, aux_weight, overfit_check, seed qua `base.yaml`) giữ nguyên.
- `scripts/p5/train_p5_semantic_unfreeze.py` — xem mục trên. Có `--overfit-check` và `--max-steps`
  giống mọi script train khác trong repo. Log: sha256 init_ckpt + đối chiếu P4a, tổng/trainable/frozen
  tham số, tham số trainable theo TỪNG nhánh (detail/segment/bga/head/aux2..aux5_4), optimizer param
  group + lr, VRAM đỉnh, loss, checkpoint path+sha256 — ghi vào `metrics.json` của mỗi run (giống mọi
  script train khác, không cần ghi tay).
- `tests/p5/test_train_p5_semantic_unfreeze.py` — 15 test (guard `init_ckpt`, đối chiếu sha256 với
  P4a, freeze đúng theo nhánh, BN running stats đông cứng, gradient/update đúng nhánh, optimizer
  groups). Đã pass cùng `pytest` toàn repo (257 passed, 4 skipped).

## Đã verify trên máy thật (RTX 3050 Ti Laptop, 4 GiB) — 2026-12-07

```
python -X utf8 scripts/p5/train_p5_semantic_unfreeze.py --config configs/p5/train_p5_semantic_unfreeze.yaml --overfit-check
python -X utf8 scripts/p5/train_p5_semantic_unfreeze.py --config configs/p5/train_p5_semantic_unfreeze.yaml --max-steps 30
```

- **overfit-check**: ĐẠT — loss đầu=10.8171, loss cuối=0.5351, tỉ lệ=0.0495 (ngưỡng 0.2).
- **init_ckpt**: khớp sha256 với `configs/p4/train_p4a_stage3_acdc_finetune.yaml`
  (`95c8bdac...3d98b2c`, = P3a epoch10, mIoU 26.67 acdc_valid).
- **tham số**: tổng=4.330.623, trainable=3.811.391 (88,0%), frozen (Detail Branch)=519.232. Theo
  nhánh: segment=1.159.504, bga=478.720, head=300.307, aux2=37.475, aux3=112.211, aux4=374.291,
  aux5_4=1.348.883.
- **optimizer**: group `semantic` (119 tensor, 1.159.504 tham số, lr=1e-5); group `bga_head_aux`
  (54 tensor, 2.651.887 tham số, lr=1e-4).
- **timing** (`--max-steps 30`, dữ liệu ACDC train thật): 30 bước trong 6,9s -> ước lượng **137,0
  s/epoch** (599 bước/epoch, batch_size=2) — gần với P4a Stage 3 (147,4 s/epoch), KHÔNG chậm hơn đáng
  kể dù backprop thêm qua Semantic Branch.
- **VRAM đỉnh** (30 bước thật): `max_allocated=0,898 GiB`, `max_reserved=1,088 GiB` — **thấp hơn hẳn**
  ngưỡng VramGuard 3,6 GiB (90% của 4 GiB). **KHÔNG cần fallback P5a** (unfreeze chỉ `S5_4`+`S5_5` của
  `model.segment`) — Semantic Branch unfreezing TOÀN BỘ vẫn nằm trong budget VRAM dư nhiều, có thể vì
  Semantic Branch của BiSeNetV2 nhẹ (kênh nhỏ 16→128, giảm không gian nhanh bằng stride).

## Số epoch

`epochs: 20` giống P4a — GIÁ TRỊ BAN ĐẦU chưa tune riêng cho P5, theo đúng quy ước "copy P4a, chỉ đổi
đúng 1 điểm" của CLAUDE.md. Vì timing đo được (~137s/epoch) tương đương P4a và đã verify ổn định VRAM,
không cần đổi epochs trước khi chạy dài.

## Kết quả (ĐÃ CHẠY + ĐÃ EVAL — 2026-12-07)

Train đầy đủ (20 epoch) + eval 4 checkpoint trên acdc_valid + eval checkpoint tốt nhất trên
cityscapes_val đã xong. Số liệu thật + phân tích đầy đủ: `docs/HANDOFF_P5_to_C.md`. Tóm tắt: P5
(checkpoint final/epoch20, tốt nhất) đạt **49,35 ACDC mIoU** (so với P4a 37,95, +11,40 điểm) VÀ
**61,14 Cityscapes-val mIoU** (so với P4a 60,53, +0,61) — thắng P4a trên MỌI trục, không đánh đổi
forgetting. Night cải thiện tương đối lớn nhất (+75% so với P4a).

## Trình tự chạy tiếp theo (chưa chạy — chờ người dùng xác nhận, chỉ 1 lần train đầy đủ do hạn chế GPU)

```
python -X utf8 scripts/p5/train_p5_semantic_unfreeze.py --config configs/p5/train_p5_semantic_unfreeze.yaml
```

Ước lượng: 20 epoch × ~137s ≈ 2740s (~45–46 phút), VRAM đỉnh dự kiến tương tự lúc đo (~1,1 GiB reserved,
có thể nhích lên chút ở các bước log/save checkpoint nhưng vẫn rất xa ngưỡng 3,6 GiB). Checkpoint lưu ở
`runs/train_p5_semantic_unfreeze_<ts>/model_epoch{5,10,15}.pt` + `model_final.pt` (epoch 20).

Sau khi train xong, eval TỪNG checkpoint đã lưu (giống P4a, dùng `scripts/p1/eval_p1_weather_consistency.py`
checkpoint-agnostic, không cần script eval riêng):

```
for ck in runs/train_p5_semantic_unfreeze_<ts>/model_epoch*.pt runs/train_p5_semantic_unfreeze_<ts>/model_final.pt; do
  python -X utf8 scripts/p1/eval_p1_weather_consistency.py --config configs/p1/eval_p1_acdc_valid.yaml --dataset acdc_valid --model-ckpt "$ck"
done
```

Chọn checkpoint tốt nhất theo mIoU acdc_valid cao nhất (CÙNG tiêu chí P4a — CLAUDE.md §7 "same
model-selection protocol as P4a"; có thể tái dùng logic của `scripts/p4/select_best_stage2_checkpoint.py`
bằng cách đổi `--glob`, không cần script riêng vì định dạng `metrics.json` giống nhau), rồi eval checkpoint
đó trên cityscapes_val (đo forgetting):

```
python -X utf8 scripts/p4/select_best_stage2_checkpoint.py --glob "runs/eval_p1_acdc_valid_<ts của các lần eval P5>/metrics.json" --out runs/p5_selection.json
python -X utf8 scripts/p1/eval_p1_weather_consistency.py --config configs/p1/eval_p1_cityscapes.yaml --dataset cityscapes_val --model-ckpt <checkpoint P5 được chọn>
```

KHÔNG chạy ACDC test/val chính thức (406 ảnh) ở bước phát triển này — giữ nguyên "Keep the official
ACDC final evaluation split untouched during model development and checkpoint selection" (CLAUDE.md §7).

## Hạn chế cần ghi vào báo cáo (không giấu — giống P4a, xem `docs/HANDOFF_P4_to_C.md` §5)

- Tiêu chí chọn checkpoint (mIoU acdc_valid cao nhất trong các checkpoint lưu theo epoch) đã "nhìn"
  acdc_valid trước — không phải tập test, nhưng không trung lập hoàn toàn, phải nêu rõ trong
  Method/Limitation.
- 1 lần chạy / 1 seed (42) — không có khoảng tin cậy; biến động epoch-to-epoch (nếu có, giống P3a/P4a)
  không phân biệt được overfit thật hay nhiễu.
- P5 có thể KHÔNG tốt hơn P4a (câu hỏi nghiên cứu mở, CLAUDE.md §8 "Do not assume P5 must outperform
  P4a") — báo cáo trung thực cả kết quả âm (ví dụ nếu unfreeze Semantic Branch làm tăng catastrophic
  forgetting trên Cityscapes-val, hoặc không cải thiện night mIoU).
- Nếu phải dùng fallback P5a (không cần trong lần verify này, xem mục VRAM trên) thì phải ghi rõ đây là
  P5a — một biến thể khác, KHÔNG báo cáo lẫn với P5 "Semantic Branch unfreeze toàn bộ".
