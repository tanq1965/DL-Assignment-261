# P6 — Hyperbolic Uncertainty Loss (HyperUL)

Tài liệu nội bộ (tiếng Việt), hạ tầng cho P6. Không sửa `docs/HANDOFF.md`, `docs/HANDOFF_P_to_C.md`,
`docs/HANDOFF_P4_to_C.md`, `docs/HANDOFF_P5_to_C.md`, `docs/protocol.md`, `docs/P4A_PLAN.md`,
`docs/P5_PLAN.md`, hay bất kỳ file/config/checkpoint của B0/B1/P1/P2/P3/P4a/P5. P6 chỉ thêm/sửa file
dưới `configs/p6/`, `scripts/p6/`, `src/engine/p6/`, `tests/p6/`, `docs/P6_PLAN.md`.

**REVISED 2026-12-07 (lần 2) — P6 là thí nghiệm train CUỐI CÙNG của dự án.** Thiết kế ban đầu (P6 = P4a
+ HyperUL, chưa train đầy đủ) bị thay bằng thiết kế mới: **P6 = P5 + HyperUL**. KHÔNG tạo P6a/P6b —
vẫn giữ tên P6, chỉ sửa code/config/doc hiện có tại chỗ. Lý do đổi: P5 (Semantic Branch mở trainable)
đã thắng P4a trên MỌI trục đo được (`docs/HANDOFF_P5_to_C.md`), nên câu hỏi nghiên cứu đáng giá hơn là
"HyperUL có cải thiện thêm trên NỀN TỐT NHẤT hiện có (P5) không" — cô lập biến "hàm loss" trên nền P5
thay vì trên nền P4a đã bị vượt.

## Nguồn

Chen, Peng, Cao, Röning, "Hyperbolic Uncertainty Aware Semantic Segmentation", IEEE Trans. Intelligent
Transportation Systems, DOI 10.1109/TITS.2023.3312290 (bản PDF trong repo:
`refer/nbnfioulu-202311303447.pdf`). Paper test trực tiếp trên **BiSeNetV2 + ACDC** (cùng model/dataset
của nhóm), nên khớp setup sẵn có mà không cần đổi kiến trúc. Đã đọc lại Eq. 9–14 (mục IV.A của paper,
trang 5–6) khi revise sang nền P5 để kiểm tra lại công thức — xem mục "Đã review lại công thức" dưới
đây. Tham khảo thêm (KHÔNG implement, chỉ dùng để so sánh/bàn luận trong báo cáo):
`refer/2611.20864v1.pdf` (LiDSeg) — framework nặng hơn, không làm ở đây vì chi phí implementation lớn
hơn nhiều so với lợi ích biên trong thời gian còn lại của dự án.

## Quan hệ với P4a/P5 (REVISED)

```
P4a  (CE,      backbone đóng băng hoàn toàn)                     <- baseline gốc (person A/B)
P5   (CE,      Semantic Branch mở trainable)                      <- trục "chiến lược đóng băng", THẮNG P4a mọi trục
P6   (HyperUL, Semantic Branch mở trainable, GIỐNG P5)            <- trục "hàm loss", TRÊN NỀN P5
```

P6 = P5 (`scripts/p5/train_p5_semantic_unfreeze.py`) với MỘT thay đổi duy nhất: **hàm loss** của đầu
chính (CE -> HyperUL). Mọi thứ khác GIỐNG P5 tuyệt đối: cùng `init_ckpt` (= P3a epoch10, KHÔNG PHẢI
checkpoint P5/P4a đã train), cùng chiến lược đóng băng (Detail Branch đóng băng, Semantic Branch HOÀN
TOÀN trainable bao gồm affine BN, BN running stats đông cứng ở CẢ HAI nhánh backbone), cùng 2 param
group optimizer (`lr_semantic=1e-5`, `lr_head=1e-4`), cùng batch_size/aux_weight/seed. **`epochs=20`
(KHÔNG PHẢI 40)** — so sánh có kiểm soát (controlled comparison) chính của P6 là **P5-20** (cùng
training budget); P5-40 (chạy thêm sau, epoch_count khác) chỉ dùng làm THAM CHIẾU, không phải baseline
cho P6 — nếu P6 khác P5-40, không thể biết là do loss hay do số epoch khác nhau.

`scripts/p6/train_p6_hyperul.py` TÁI DÙNG trực tiếp (không viết lại) từ
`scripts/p5/train_p5_semantic_unfreeze.py`: `freeze_for_p5`, `re_freeze_bn`, `build_param_groups`,
`param_counts`, `trainable_param_counts`, `FROZEN_PARAM_BRANCHES`, `TRAINABLE_BRANCHES`,
`BN_FROZEN_BRANCHES`. `verify_init_ckpt_matches_p5` đối chiếu sha256 với init_ckpt khai trong
`configs/p5/train_p5_semantic_unfreeze.yaml` lúc chạy và DỪNG nếu lệch (giống cơ chế cũ, chỉ đổi mốc so
sánh từ P4a sang P5). `tests/p6/test_train_p6_hyperul.py::test_main_reuses_p5_freeze_and_param_group_functions`
kiểm tra bằng `is` (identity), không chỉ tên, để chắc không có bản copy-paste lệch sau này.

## Công thức HyperUL (`src/engine/p6/losses.py`) — KHÔNG đổi khi revise sang nền P5

Hàm loss (`hyperul_main`, `hyperul_main_plus_aux`, `hyperbolic_distance_from_origin`) giữ NGUYÊN so với
thiết kế ban đầu — chỉ đổi SCRIPT/CONFIG dùng nó (freeze/optimizer/epochs), không đổi công thức toán.

Paper: ánh xạ embedding Euclidean `v` (= logits đầu chính, 19 chiều/pixel, "embeddings of the last
layer" theo abstract+Fig.2 paper) sang Hyperbolic space bằng exponential map TẠI GỐC (Eq. 2), rồi dùng
khoảng cách hyperbolic `d_c(x, 0)` về gốc làm thước đo uncertainty (Eq. 9): khoảng cách CÀNG XA gốc =
pixel CÀNG tự tin.

**Đơn giản hoá quan trọng, đã verify bằng số (không phải suy đoán):** với base point = gốc,
`d_c(exp_0^c(v), 0) = 2·‖v‖` là **đẳng thức toán học đúng với MỌI độ cong c > 0** (artanh là nghịch đảo
đúng của tanh trên toàn miền thực). Đã kiểm tra bằng Python (so khớp công thức tanh/artanh đầy đủ với
`2*||v||` trên nhiều giá trị c, float64, sai số ~0). Hệ quả:

1. Tham số `c` (độ cong Poincaré Ball) **không ảnh hưởng uncertainty tương đối** — chỉ dùng qua tỉ lệ
   `d_x/d_max` (Eq. 10), hằng số 2 và c triệt tiêu hoàn toàn trong tỉ lệ. Đây là lý do toán học cho quan
   sát thực nghiệm "mIoU ổn định với các giá trị c khác nhau" ở Bảng VIII của paper — ở thiết kế
   base-point=gốc này, nó là MỘT ĐẲNG THỨC chứ không phải quan sát thực nghiệm.
2. Tính trực tiếp bằng công thức tanh/artanh đầy đủ (như viết nguyên văn trong paper) **sẽ lỗi số thật**
   trong float32: đã verify bằng số — `tanh(z)` bão hoà CHÍNH XÁC về `1.0` khi `|z| > ~10` (norm embedding
   thực tế của logits CE cho pixel được phân loại tự tin dễ vượt 10), khi đó `artanh(1.0) = inf`, hoặc nếu
   có clamp thì trả về MỘT HẰNG SỐ SAI cố định (đã đo được: luôn ~8.32 bất kể giá trị thật là 10, 15, hay
   30) — hoàn toàn vô nghĩa, không phải lỗi hiếm. Code dùng thẳng `2*torch.linalg.vector_norm(v, dim=1)`,
   KHÔNG bao giờ tràn số, và cho kết quả TOÁN HỌC GIỐNG HỆT (không phải xấp xỉ).

Field `c` trong `configs/p6/train_p6_hyperul.yaml` được giữ lại (giá trị 1.0) chỉ để đối chiếu minh bạch
với paper khi viết báo cáo — **không dùng trong code**.

**Uncertainty weight** (Eq. 10, 11): `d = d_c(x,0) / d_c(u,0)` (u = pixel tự tin nhất TRONG ảnh đó, tức
`d_max` của ảnh), `uw_x = 1 / log(t + d)`. `t` mặc định = `e ≈ 2.718281828` (mặc định paper).

### Đã review lại công thức khi revise sang nền P5 (2026-12-07) — ĐỐI CHIẾU TRỰC TIẾP VỚI TRANG 5–6 PAPER

Đọc lại nguyên văn Eq. 9–14 của paper (trích xuất từ `refer/nbnfioulu-202311303447.pdf`, trang 5–6) để
xác nhận implementation hiện tại còn đúng trước khi dùng cho lần train chính thức cuối cùng của dự án.
Kết luận: **KHÔNG tìm thấy lỗi cần sửa** — cả 2 điểm vốn đã được nhóm ghi chú là "diễn giải/đơn giản hoá"
đều khớp với văn bản paper:

- **Eq. 13 (OHUEM) — bản PDF trích xuất thật sự mất subscript** (xác nhận lại, không phải suy đoán):
  công thức trích ra là `d_c^{hr} = d_c(x,0) + hr·(d_c(u,0) − d_c(x,0))` với "x" xuất hiện ở CẢ vế trái
  (`d_c^{hr}` là ngưỡng cho pixel x) và vế phải (cùng ký hiệu x) — nếu đọc y nguyên, ngưỡng này luôn
  `>= d_c(x,0)` với mọi `hr >= 0`, khiến điều kiện giữ pixel (`d_c(x,0) <= d_c^{hr}`) LUÔN ĐÚNG bất kể
  `hr`, mâu thuẫn trực tiếp với văn bản ngay sau đó: "hr=1 means that all pixel losses will be
  considered" (ngụ ý hr<1 phải LOẠI một số pixel) và "OHUEM only considers the losses of these pixels
  with **top uncertainty**" (ngụ ý chỉ giữ pixel uncertainty cao = d NHỎ, không phải mọi pixel). Cách
  đọc nhất quán DUY NHẤT với 2 câu văn bản này: ký hiệu "x" ở vế phải phải là pixel ÍT TỰ TIN NHẤT
  (`d_min` của ảnh, không phải chính pixel x đang xét), cho `threshold = d_min + hr·(d_max − d_min)` —
  ĐÚNG như implementation hiện tại (`hyperul_main`, biến `thresh`). Xác nhận lại: cách đọc này khớp cả
  2 câu mô tả bằng lời (`hr=1` → `threshold=d_max` → giữ MỌI pixel; `hr` nhỏ → ngưỡng gần `d_min` → chỉ
  giữ pixel distance nhỏ = uncertainty cao). Giữ nguyên ghi chú minh bạch: đây là suy luận của nhóm từ
  mô tả bằng lời + yêu cầu nhất quán nội bộ của paper, không phải trích dẫn ký hiệu chắc chắn 100%.
- **`v` = logits đầu chính (19 chiều), không phải một embedding ẩn riêng** — paper chỉ nói "Euclidean
  embeddings v... which is the last layer of the segmentation model" (mục IV.A.6) mà không cho biết số
  chiều cụ thể; cách đọc "last layer = logits trước softmax" khớp Fig. 2 (embedding v đi thẳng vào
  exponential map rồi vào loss, không qua lớp nào khác) và là cách đọc phổ biến trong các paper
  hyperbolic-segmentation khác (coi vector logit C chiều là "embedding"). Giữ nguyên lựa chọn này.
- **Công thức uncertainty weight/Eq. 10-11, reduction loss**: khớp nguyên văn, không có điểm mơ hồ.

**Kết luận**: giữ nguyên toàn bộ hyperparameter (`t=2.718281828`, `h_r=1.0`, `c=1.0` không dùng) và công
thức `src/engine/p6/losses.py` của thiết kế ban đầu — không có correctness issue nào phát sinh từ việc
đổi nền sang P5 (hàm loss độc lập với chiến lược đóng băng/optimizer).

**Đầu phụ (aux2..aux5_4): KHÔNG áp HyperUL**, vẫn CE thường nhân `aux_weight` (giống mọi method P khác,
`ce_main_plus_aux` của `src/engine/p1/losses.py`). Quyết định: cô lập đúng MỘT thay đổi (hàm loss CỦA
ĐẦU CHÍNH) so với P5, không trộn với thay đổi deep-supervision.

## Hyperparameter mặc định cho lần chạy chính (KHÔNG đổi)

- `t = 2.718281828` (mặc định paper).
- `h_r = 1.0` — GIỮ MỌI pixel, chỉ áp soft-weight theo uncertainty (uw_x), **KHÔNG prune cứng (OHUEM)**.
  Chọn vậy để cô lập đúng MỘT biến (uncertainty weighting) so với P5 trong lần chạy chính duy nhất
  (CLAUDE.md: hạn chế GPU/deadline, chỉ 1 lần train đầy đủ). Thử `h_r < 1` (OHUEM cứng hơn, paper gợi ý
  `{0.3, 0.5, 0.7, 0.9}`) là ablation PHỤ, không bắt buộc — và sẽ KHÔNG làm vì P6 là thí nghiệm train
  cuối cùng của dự án (không có P7).

## Đã verify trên máy thật (RTX 3050 Ti Laptop, 4 GiB) — 2026-12-07 (lần 2, sau revise sang nền P5)

```
python -X utf8 scripts/p6/train_p6_hyperul.py --config configs/p6/train_p6_hyperul.yaml --overfit-check
python -X utf8 scripts/p6/train_p6_hyperul.py --config configs/p6/train_p6_hyperul.yaml --max-steps 30
```

- **unit test**: `pytest tests/p6` — 18 test (tăng từ 15: thêm 3 test kiểm tra tái dùng P5 + epochs=20 +
  config dùng lr_semantic/lr_head). Pass. **Toàn bộ repo**: `pytest` — 275 passed, 4 skipped (checkpoint
  thiếu trên máy, bình thường), KHÔNG ảnh hưởng P1–P5.
- **init_ckpt**: khớp sha256 với `configs/p5/train_p5_semantic_unfreeze.yaml`
  (`95c8bdac...3d98b2c`, = P3a epoch10) — log: "đối chiếu init_ckpt với P5: sha256 KHỚP".
- **đóng băng + tham số** (log thật, KHỚP CHÍNH XÁC với P5): `('detail',)` đóng băng param, BN running
  stats đông cứng `('detail', 'segment')`, tổng tham số=4.330.623, trainable=3.811.391 (detail=0,
  segment=1.159.504, bga=478.720, head=300.307, aux2=37.475, aux3=112.211, aux4=374.291,
  aux5_4=1.348.883), `detail.training=False`, `segment.training=False` (BN eval, nhưng vẫn backprop
  affine vì requires_grad=True — xem docstring `re_freeze_bn` trong `scripts/p5/...`).
- **optimizer groups** (log thật, KHỚP CHÍNH XÁC với P5): `semantic` lr=1e-5 n_params=1.159.504;
  `bga_head_aux` lr=1e-4 n_params=2.651.887.
- **overfit-check**: ĐẠT — loss đầu=10.7010, loss cuối=0.5336, tỉ lệ=0.0499 (ngưỡng 0.2) — loss giảm
  đơn điệu suốt 300 bước, xác nhận gradient chảy đúng qua HyperUL + Semantic Branch (không NaN/Inf ở bất
  kỳ bước nào).
- **timing** (`--max-steps 30`, dữ liệu ACDC train thật, batch_size=2): 30 bước trong 15,9s → ước lượng
  **316,6 s/epoch** (599 bước/epoch) → 20 epoch ≈ 6.332s ≈ **~106 phút**. CẢNH BÁO hiệu chỉnh: với P5,
  ước lượng từ `--max-steps 30` (137s/epoch) thấp hơn tốc độ thật khi train sustained dài (quan sát thực
  tế từ log P5-40: ~204-216s/epoch, tức ước lượng ngắn thấp hơn ~1,5x thực tế, có thể do GPU laptop
  nóng lên/throttle khi chạy liên tục). Áp hệ số an toàn tương tự cho P6: thực tế có thể mất
  **~110-160 phút** cho 20 epoch, KHÔNG PHẢI đúng 106 phút. Vẫn hợp lý trong 1 lần train/method.
- **VRAM đỉnh** (30 bước thật): `max_allocated=0,915 GiB`, `max_reserved=1,160 GiB` — thấp hơn hẳn
  ngưỡng VramGuard 3,6 GiB; cao hơn bản P6 cũ (freeze P4a: ~0,78/1,03 GiB) vì giờ có thêm Semantic
  Branch trainable (giống P5: ~0,90/1,09 GiB) — hợp lý, không cần giảm batch_size/resolution.

## Số epoch

`epochs: 20` — **CỐ Ý khác P5 (40)**, để P6 có so sánh kiểm soát (controlled comparison) với **P5-20**
(cùng training budget). P5-40 là một lần chạy thêm riêng của P5 (không phải baseline chính thức), có
trade-off forgetting khác (`docs/HANDOFF_P5_to_C.md` §2b/3b) — nếu P6 train 40 epoch rồi so với P5-40,
không thể tách biệt được "cải thiện do HyperUL" với "cải thiện do train lâu hơn". P6 là thí nghiệm train
CUỐI CÙNG của dự án — không có vòng lặp P6-40 sau này.

## Trình tự chạy tiếp theo (CHƯA chạy full training — chờ người dùng chạy tay)

```
python -X utf8 scripts/p6/train_p6_hyperul.py --config configs/p6/train_p6_hyperul.yaml
```

Ước lượng: 20 epoch, **~110-160 phút** (xem cảnh báo hiệu chỉnh ở mục timing trên), VRAM đỉnh dự kiến
~1,0-1,2 GiB reserved (an toàn, xa ngưỡng guard 3,6 GiB). Checkpoint lưu ở
`runs/train_p6_hyperul_<ts>/model_epoch{5,10,15}.pt` + `model_final.pt` (epoch 20).

Sau khi train xong, eval TỪNG checkpoint (giống P4a/P5, `scripts/p1/eval_p1_weather_consistency.py`
checkpoint-agnostic) trên acdc_valid, chọn checkpoint tốt nhất theo mIoU acdc_valid cao nhất (CÙNG tiêu
chí P4a/P5, KHÔNG đụng ACDC test/val chính thức 406 ảnh ở bước này), rồi eval checkpoint được chọn trên
cityscapes_val để đo forgetting. Lệnh cụ thể: xem CLAUDE.md §9 (handoff cuối) hoặc phần cuối
`docs/HANDOFF_P5_to_C.md` làm mẫu lệnh (cùng pattern, đổi tên run).

## Hạn chế cần ghi vào báo cáo (không giấu — giống P4a/P5)

- Diễn giải Eq. 13 (OHUEM) là suy luận từ mô tả bằng lời của paper (đã đối chiếu lại 2026-12-07, xem
  mục "Đã review lại công thức" trên), không phải trích dẫn ký hiệu chắc chắn 100% (bản PDF trích xuất
  mất subscript) — ghi rõ trong Method.
- Đơn giản hoá `d_c(x,0) = 2·||v||` là đẳng thức toán học đã verify bằng số (không phải xấp xỉ), nhưng
  là một LỰA CHỌN CÀI ĐẶT khác với việc viết nguyên văn công thức tanh/artanh của paper (vốn lỗi số ở
  float32) — ghi rõ lý do (tránh NaN/hằng số sai) trong Method, không trình bày như thể trích y nguyên
  công thức paper mà không giải thích.
- `h_r=1.0` ở lần chạy chính = KHÔNG bật OHUEM pruning, chỉ bật uncertainty weighting — nếu kết quả
  không cải thiện so với P5, không thể kết luận "HyperUL không có ích" một cách đầy đủ vì chưa thử biến
  thể OHUEM (h_r<1); nêu rõ đây là giới hạn phạm vi thử nghiệm (1 lần train, 1 seed, 1 cấu hình h_r).
- 1 lần chạy / 1 seed (42), giống mọi method P khác — không có khoảng tin cậy.
- So sánh có kiểm soát chính là P6 vs P5-20 (cùng 20 epoch). P5-40 chỉ dùng làm tham chiếu bổ sung —
  không được dùng để kết luận "P6 tốt/kém hơn P5" một cách trực tiếp (khác training budget).
- Không giả định P6 phải tốt hơn P5/P4a — báo cáo trung thực cả kết quả âm. P6 là thí nghiệm train cuối
  cùng của dự án; sau khi có kết quả, tổng hợp toàn bộ (B0→P6) để handoff cho C viết báo cáo, không mở
  thêm method mới (không có P7).
