# HANDOFF: bàn giao cho B (phương pháp đề xuất) và C (so sánh, ablation, báo cáo)

Tài liệu nội bộ (tiếng Việt). README.md (tiếng Anh) là bản nộp; file này nói thêm những gì hai bạn cần để làm tiếp.
Quy tắc tiền xử lý và đánh giá nằm ở [protocol.md](protocol.md); lệnh cài đặt, dữ liệu, checkpoint và tái lập ở
[../README.md](../README.md). **Mọi con số dưới đây đo trên RTX 3050 Laptop; trên Colab T4 mới có hai số B0 (README mục 10), chưa có số nào khác.**

## 1. Hiện trạng

| Hạng mục | Trạng thái |
|---|---|
| Dữ liệu, split, dataloader, metric, giao thức đánh giá | xong, có test |
| B0 (mô hình gốc), B1 (AdaBN, ba biến thể) | xong, số ở mục 6 |
| B2 (BN affine), B3 (chỉ decoder) | chưa làm (A làm, cần mã huấn luyện) |
| Phương pháp P (B), so sánh/ablation/chi phí (C) | chưa làm |
| Chạy trên Colab | B0 suy luận đã kiểm một lần trên Colab T4 (2026-11-29); `adapt_bn.py`/B1 và huấn luyện **chưa kiểm** (mục 9) |
| Train lại BiSeNetV2 trên Cityscapes | không làm; dùng checkpoint công khai release 0.1.0 (README mục 4), tái lập 74,60 mIoU trên Cityscapes val (tác giả công bố 74,52) |

## 2. Dùng gì có sẵn (cho B)

Các hàm dưới đây có chữ ký thật trong mã (số dòng tính tại thời điểm viết):

| Thành phần | Chữ ký | Vị trí |
|---|---|---|
| Dựng mô hình | `build_model(n_classes=19, aux_mode="train", head_mid_chan=256)` | `src/models/build.py:20` |
| Nạp trọng số | `load_pretrained(model, path, strict=True)`, trả báo cáo missing/unexpected | `src/models/build.py:45` |
| Mô hình để eval | `load_eval_model(path, n_classes=19, head_mid_chan=256)`: dựng ở `train`, nạp strict, rồi `aux_mode='eval'` và `.eval()` | `src/models/build.py:60` |
| Dataset ACDC | `ACDCDataset(root, list_path, data_cfg, mode="train"\|"eval", seed=42, allow_test=False, ignore_label=255)` trả `(ảnh [3,H,W] float32, nhãn [H,W] int64)` | `src/data/acdc_dataset.py:85` |
| Dataloader tái lập | `make_loader(dataset, batch_size, shuffle, seed, num_workers=0, **kw)` | `src/data/acdc_dataset.py:117` |
| Dự đoán lúc eval | `predict_labels(net, imgs, out_size, data_cfg, input_size=None)` (làm tròn bội 32, upsample, argmax) | `src/engine/predict.py:22` |
| Kích thước eval từ config | `resolve_eval_size(cfg["data"]["eval_size"])` (`"native"` thành `None`) | `src/engine/predict.py:11` |
| Metric | `ConfusionMatrix(n_classes=19, ignore_label=255)`, `.update(preds, labels)`, `.compute()` | `src/engine/metrics.py:7` (lớp), `:14` (`update`), `:24` (`compute`) |
| Thiết lập chạy | `setup_runtime(deterministic=False, log=None)`: tắt TF32, `cudnn.benchmark=False` | `src/engine/runtime.py:17` |
| CUDA dùng được? | `cuda_usable()`: `is_available()` và `device_count() > 0` | `src/engine/runtime.py:34` |
| Chọn thiết bị theo config | `require_device(requested)`: trả `requested`; nếu là `"cuda"` mà không dùng được thì `SystemExit` có thông báo | `src/engine/runtime.py:42` |
| Hàng rào VRAM | `VramGuard.from_config(cfg["runtime"], log=...)`, gọi `guard.check(step)` sau mỗi bước | `src/engine/runtime.py:62` (lớp `VramGuard`), `:77` (`from_config`), `:84` (`check`) |
| Seed | `set_seed(seed)` | `src/engine/seed.py:8` |
| Log một lần chạy | `RunLogger(runs_dir, run_name, config_path, seed=None)`: ghi `config.yaml`, `log.txt`, `metrics.json` | `src/engine/logger.py:8` |
| Thống kê BN (AdaBN) | `extract_bn_stats`, `load_bn_stats(net, path_or_dict)` | `src/engine/adabn.py:53` (`extract_bn_stats`), `:77` (`load_bn_stats`) |

Ví dụ ngắn, **chạy từ gốc repo** (giá trị `head_mid_chan` luôn lấy từ config, không ghi cứng):

```python
import torch
from src.data.acdc_dataset import ACDCDataset, make_loader
from src.engine.adabn import load_bn_stats
from src.engine.config import load_config, load_paths
from src.engine.metrics import ConfusionMatrix
from src.engine.predict import predict_labels, resolve_eval_size
from src.engine.runtime import VramGuard, setup_runtime
from src.engine.seed import set_seed
from src.models.build import build_model, load_eval_model, load_pretrained

cfg = load_config("configs/base.yaml")
paths = load_paths("local")                       # configs/paths_local.yaml
hm = cfg["model"]["head_mid_chan"]
dev = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"   # xem lưu ý dưới
set_seed(cfg["seed"])
setup_runtime(cfg["runtime"]["deterministic"])

# Huấn luyện: mô hình có 4 đầu phụ (aux_mode="train"), nạp checkpoint
model = build_model(cfg["num_classes"], "train", hm)
load_pretrained(model, paths["pretrained_ckpt"], strict=True)
train_ds = ACDCDataset(paths["acdc_trainval_root"], "splits/acdc_train.txt", cfg["data"], mode="train", seed=cfg["seed"])
loader = make_loader(train_ds, 2, True, cfg["seed"], num_workers=cfg["data"]["num_workers"])
guard = VramGuard.from_config(cfg["runtime"], log=print) if dev == "cuda" else None   # chỉ có ý nghĩa với GPU
# for step, (x, y) in enumerate(loader, 1): ...; (guard.check(step) nếu guard)

# Đánh giá trên validation của nhóm, đúng giao thức
net = load_eval_model(paths["pretrained_ckpt"], cfg["num_classes"], hm).to(dev)   # B0: thống kê BN của checkpoint
val_ds = ACDCDataset(paths["acdc_trainval_root"], "splits/acdc_valid.txt", cfg["data"], mode="eval")
cm = ConfusionMatrix(cfg["num_classes"], cfg["ignore_label"])
input_size = resolve_eval_size(cfg["data"]["eval_size"])
x, y = val_ds[0]
pred = predict_labels(net, x[None].to(dev), y.shape, cfg["data"], input_size)   # [1, H, W]
cm.update(pred, y[None])
print(cm.compute()["miou"])

# Nạp thống kê BN của B1 (sau khi đã chạy adapt_bn.py): dùng load_eval_model, rồi load_bn_stats
net_b1 = load_eval_model(paths["pretrained_ckpt"], cfg["num_classes"], hm).to(dev)
load_bn_stats(net_b1, "runs/bn_stats/b1_adabn_exact/bn_stats.pt")   # strict: đủ 62 BN
```

Lưu ý khi viết mã huấn luyện (thông tin kỹ thuật, không phải quy định):
- Mô hình ở `aux_mode="train"` có 62 BatchNorm (54 trên đường suy luận và 8 trong 4 đầu phụ). Mô hình dựng bằng `build_model(..., "eval")` chỉ có 54 BN (không có đầu phụ); `load_eval_model` dựng ở `train` nên vẫn giữ 62 BN và chỉ đặt `aux_mode='eval'` sau khi nạp (xem các dòng dưới).
  `load_eval_model` đặt `.eval()`; nếu muốn đông cứng thống kê BN của backbone khi huấn luyện, phải tự đặt các module đó
  về `eval()` sau mỗi lần gọi `model.train()`.
- `predict_labels` không gọi `.eval()`; người gọi đặt chế độ mô hình.
- Trên máy Windows của A, khi đặt `CUDA_VISIBLE_DEVICES=""` thì `torch.cuda.is_available()` vẫn trả `True` nhưng
  `torch.cuda.device_count()` là 0; vì vậy ví dụ trên kiểm cả hai. Các script `eval_model.py`, `adapt_bn.py`, `measure_cost.py` và `src/engine/sysinfo.py` dùng chung `cuda_usable()`/`require_device()` ở `src/engine/runtime.py` (kiểm cả `is_available()` và `device_count()`); config yêu cầu cuda mà không dùng được thì script dừng với thông báo.
- Số tham số: `build_model(19, "eval", 256)` có 2.457.763 tham số và 54 BN (không có đầu phụ). `build_model(19, "train", 256)`
  và `load_eval_model` có 4.330.623 tham số và 62 BN: `load_eval_model` vẫn giữ 4 đầu phụ (dựng ở `train`, chỉ đặt
  `aux_mode='eval'` sau khi nạp) nhưng không chạy chúng. B0 và B1 không train tham số nào.
  Các số `n_trainable` trong `runs/measure_*` (nếu bạn có bản `runs/` của A) đo khi head còn rộng 1024, nên **không dùng lại**.
- `bn_stats.pt` chứa 62 BN (`running_mean`, `running_var`, `num_batches_tracked`); 54 BN thay đổi (7.896 kênh), 8 BN
  của đầu phụ giữ giá trị checkpoint.
- **Không** dùng `build_model(..., "eval")` với `load_bn_stats`: mô hình đó thiếu 8 BN của đầu phụ nên nạp strict báo lỗi.
  Dùng `load_eval_model`.

## 3. Cho C: định dạng kết quả

`scripts/eval_model.py` ghi `runs/<tên>_<thời gian>/metrics.json` (cùng `config.yaml`, `log.txt`). Khoá của lần đo trên
`acdc_valid` (mọi tỉ lệ là số thực 0-1, không phải phần trăm):

| Khoá | Nội dung |
|---|---|
| `dataset`, `list`, `n_images`, `n_per_condition` | tập, file danh sách, số ảnh, số ảnh mỗi điều kiện (fog, night, rain, snow) |
| `checkpoint`, `checkpoint_sha256`, `head_mid_chan` | checkpoint và hash (phải là `8eb11fd6…be242b80`) |
| `bn_stats`, `bn_stats_sha256` | file thống kê BN đã nạp (`null` với B0) |
| `eval_size`, `input_shapes`, `net_input_shapes` | `native`; cỡ ảnh gốc; cỡ vào mạng sau làm tròn bội 32 |
| `miou`, `n_classes_in_mean`, `pixel_acc` | tổng trên toàn split |
| `iou` | dict tên lớp (19 lớp) tới IoU, tổng |
| `per_condition` | mỗi điều kiện: `n_images`, `miou`, `iou`, `pixel_acc`, `n_classes_in_mean`, `confusion_matrix` |
| `confusion_matrix` | 19x19 số nguyên, hàng = nhãn thật, cột = dự đoán, đã bỏ nhãn 255 |
| `total_sec`, `model_sec`, `max_allocated_gib`, `max_reserved_gib` | thời gian và VRAM đỉnh của lần chạy |
| `runtime` | cờ runtime từ base.yaml |
| `verdict` | `null` với `acdc_valid` (phép đo, không có ngưỡng) |

Số điểm ảnh có nhãn của một điều kiện = tổng các phần tử của `per_condition[c].confusion_matrix`. mIoU theo điều kiện
được tính từ ma trận riêng của điều kiện đó, trung bình trên lớp có `TP+FP+FN > 0` (`n_classes_in_mean`). Tổng không
phải trung bình của bốn điều kiện: nó là IoU tính từ ma trận cộng dồn cả split.

Với Cityscapes val (`--dataset cityscapes_val`) `metrics.json` có các khoá: `dataset`, `n_images`, `checkpoint`,
`checkpoint_sha256`, `head_mid_chan`, `eval_size`, `input_shapes`, `net_input_shapes`, `bn_stats`, `bn_stats_sha256`
(hai khoá `net_input_shapes`, `bn_stats*` chỉ có ở lần chạy từ B1 trở đi), `miou`, `miou_plus1`, `iou`, `iou_plus1`,
`pixel_acc`, `n_classes_in_mean`, `reference_miou_plus1`, `diff_vs_reference` (công thức có "+1" của repo gốc, chỉ để
đối chiếu README của họ), `verdict` (kết luận theo tiêu chí ghi trước), `raw_label_values`, `raw_label_values_outside`,
`total_sec`, `model_sec`, `max_allocated_gib`, `max_reserved_gib`, `confusion_matrix`, `runtime`. Không có `list`,
`n_per_condition`, `per_condition`.

## 4. Thêm một phương pháp mới (B2, B3, P)

1. Viết file config YAML trong `configs/` (mọi lần chạy đều có config; ghi seed, độ phân giải, `num_workers`, batch).
   Đặt tên có tiền tố phương pháp (ví dụ `train_b2_*.yaml`, `eval_b2_*.yaml`).
2. Lấy seed từ `cfg["seed"]` (`set_seed`), gọi `setup_runtime(...)`, dùng `VramGuard` khi chạy trên GPU: ngưỡng mặc định là 90% tổng VRAM của GPU hiện tại (`runtime.vram_guard_gib: null` trong `configs/base.yaml`), hoặc đặt `runtime.vram_guard_gib` (GiB, so với `max_memory_reserved`) trong config nếu muốn ngưỡng khác.
3. Ghi log bằng `RunLogger`: config được sao vào `runs/<tên>/`, kết quả vào `metrics.json`.
4. Dùng cùng đường đánh giá: tập `acdc_valid`, `eval_size: native`, single-scale, không flip, `predict_labels` +
   `ConfusionMatrix`, cùng tên 19 lớp (`CLASS_NAMES` trong `scripts/eval_model.py`), cùng định dạng `metrics.json`.
5. `eval_model.py` hiện chỉ nạp `model.bn_stats` (thống kê BN) vào mô hình gốc; **chưa nạp tham số huấn luyện** nào
   khác. Hỗ trợ cho tham số huấn luyện sẽ thêm cùng B2/B3. Trước đó, để dùng eval của nhóm cho P, viết wrapper
   riêng quanh `predict_labels` + `ConfusionMatrix` (ví dụ ở mục 2) và ghi `metrics.json` cùng khoá như mục 3.

## 5. Quy ước so sánh

- Cùng split: huấn luyện trên `splits/acdc_train.txt`, chọn cấu hình trên `splits/acdc_valid.txt`.
- Cùng độ phân giải: `native` (ACDC 1080x1920 vào mạng 1088x1920), single-scale, không flip, fp32, batch 1 khi eval.
- IoU chuẩn `TP/(TP+FP+FN)` cộng dồn cả split; không dùng biến thể "+1".
- **Tập test (ACDC val, 406 ảnh) chỉ chạy một lần ở giai đoạn cuối** và không bao giờ truyền `allow_test=True` trong
  mã thường ngày. Cityscapes val dùng để đo giữ chất lượng bình thường (cho mọi phương pháp, ở cuối), không dùng chọn cấu hình.
- Báo thêm số tham số train, VRAM đỉnh và thời gian (ghi rõ GPU, batch, độ phân giải, fp32/fp16).

## 6. Baseline trên acdc_valid (402 ảnh)

mIoU (%) trên 19 lớp, pixel acc (%) tổng; lấy từ `metrics.json` của các lần chạy đã có. B1 chính là **exact**; hai biến thể kia là độ nhạy.

| Phương pháp | Tổng | fog | night | rain | snow | pixel acc |
|---|---|---|---|---|---|---|
| B0 (gốc) | 25,35 | 25,42 | 11,18 | 32,74 | 25,08 | 60,50 |
| B1 momentum | 29,78 | 27,41 | 10,30 | 40,92 | 30,71 | 64,23 |
| B1 pooled1 | 24,26 | 19,72 | 9,96 | 34,34 | 25,42 | 58,15 |
| **B1 exact** | **28,79** | 26,89 | 14,12 | 36,89 | 28,40 | 63,94 |

Cityscapes val, B0: mIoU 74,60 (pixel acc 95,67), repo gốc công bố 74,52 theo công thức có "+1".

Cấu hình tái lập:

| Phương pháp | Thích nghi | Đánh giá | Thời gian trên RTX 3050 |
|---|---|---|---|
| B0 | không | `configs/eval_b0_acdc_valid.yaml` | ~100 s |
| B1 momentum + pooled1 | `adapt_bn.py --config configs/adapt_bn.yaml --method momentum` (1198 ảnh, một lượt, sinh cả hai) | `configs/eval_b1_adabn_acdc_valid.yaml`, `configs/eval_b1s_adabn_pooled1_acdc_valid.yaml` | thích nghi ~210 s; eval ~100 s mỗi cái |
| B1 exact | `adapt_bn.py --config configs/adapt_bn_exact.yaml --method exact` (300 ảnh = mỗi ảnh thứ 4, 54 lượt) | `configs/eval_b1x_adabn_exact_acdc_valid.yaml` | thích nghi ~17 phút; eval ~110 s |

Tên config: `configs/eval_b1_adabn_acdc_valid.yaml` là biến thể **momentum** (tên giữ vì lịch sử); B1 chính là
`configs/eval_b1x_adabn_exact_acdc_valid.yaml`.

Hạn chế đã biết (đọc trước khi diễn giải bảng):
- **Night chỉ có một recording** (0351) trong validation, nên mIoU night rất phụ thuộc vào một cảnh.
- **Lớp có hỗ trợ nhỏ làm IoU theo điều kiện nhiễu**: ví dụ rider, bus, bicycle ở fog chỉ có vài nghìn điểm ảnh có nhãn.
  mIoU theo điều kiện đáng tin hơn IoU của từng lớp, nhưng vẫn nhiễu.
- **B1 nhạy với cách ước lượng thống kê**: ba biến thể chênh nhau tới ~5,5 điểm mIoU tổng. B1 chính là exact (28,79). Khi so P, báo cả B1 exact và biến thể cao nhất trên validation là momentum (29,78); pooled1 chỉ là độ nhạy.
- B1 dùng một bộ thống kê chung cho cả bốn điều kiện. Khác biệt theo điều kiện giữa B0 và B1 chưa được phân tích nguyên nhân.
- Số đo thời gian và VRAM là của RTX 3050 Laptop (4 GiB), **không phải T4**; đừng dùng làm số cho T4.
- Các ngưỡng trong `configs/measure.yaml` (3,0 GiB `max_reserved`, 1,0 s mỗi ảnh, batch thử [2,4,8]) được chốt theo GPU 4 GiB; chạy trên T4 thì C xem lại trước khi dùng làm tiêu chí.
- Mọi số ở đây là kết quả trên validation của nhóm, một lần chạy mỗi cấu hình, một seed (42); chưa có khoảng tin cậy.

## 7. Cộng tác

- **Không sửa `splits/`, `docs/protocol.md`, `configs/frozen/` (nếu có) mà không báo A.** Các file này định nghĩa
  dữ liệu và giao thức chung; đổi chúng làm số của mọi người không còn so sánh được.
- Thay đổi file chung (`src/`, `scripts/`, `configs/base.yaml`, test) qua pull request, không đẩy thẳng lên nhánh chung.
- Đừng commit dữ liệu, checkpoint hay `runs/`. Đừng ghi thông tin đăng nhập của Cityscapes/ACDC vào bất kỳ file nào.
- **Tập test ACDC chỉ chạy một lần ở giai đoạn cuối, không bao giờ truyền `allow_test`.** Guard chỉ chặn vô tình.
- Chọn siêu tham số, checkpoint và thiết kế chỉ dựa trên validation (`splits/acdc_valid.txt`).
- Không đổi tiêu chí hay ngưỡng sau khi đã thấy kết quả; ghi tiêu chí vào config trước khi chạy.
- Chạy huấn luyện dài cần "overfit một batch" trước (`scripts/overfit_one_batch.py`, CPU) và ước lượng thời gian một epoch.

## 8. Việc đang chờ

| Việc | Ai | Ghi chú |
|---|---|---|
| B2 (BN affine), B3 (chỉ decoder) | A | cần mã huấn luyện và hỗ trợ nạp tham số trong eval |
| Phương pháp P | B | dùng cùng đường đánh giá, mục 4-5 |
| So sánh, ablation, chi phí, báo cáo | C | bảng ở mục 6 là nền |
| Chạy ACDC val (test) một lần cho mọi phương pháp | cả nhóm, giai đoạn cuối | chưa chạy; `acdc_val_TEST.zip` vẫn nén |
| Cityscapes val cuối cho mọi phương pháp | cả nhóm, cuối | đo giữ chất lượng bình thường |

## 9. Điều CHƯA kiểm

- **Colab**: đã kiểm B0 suy luận một lần trên Colab T4 ngày 2026-11-29 (README mục 10: commit `69f9e61699dd8787e8b2a283ef12fb93193033eb`,
  Python 3.13.16, torch 2.14.1+cu130, numpy 2.4.6, opencv-python-headless 5.0.0.93, PyYAML 6.0.3, pytest 8.4.2,
  psutil 5.9.5; checkpoint sha256 khớp; mIoU B0 trên acdc_valid 0.253511867710632 và trên Cityscapes val
  0.7459569566627466, cả hai trong |Δ| ≤ 0.001 so với mốc; pytest 181 passed, 8 skipped). Còn **chưa kiểm** trên Colab:
  `adapt_bn.py`/B1 và huấn luyện; tốc độ và VRAM của T4 trong các việc đó. Các script đọc `configs/paths_local.yaml`; trên
  Colab hãy `cp configs/paths_colab.yaml configs/paths_local.yaml` (lần kiểm đã làm đúng như vậy; các khoá `eval_model.py`
  dùng cho `acdc_valid` và `cityscapes_val` đã được dùng thật, các khoá còn lại trong file đó chưa kiểm).
- `cityscapes_val.zip` (cho Colab): tạo và kiểm trên máy A bằng `python -X utf8 scripts/pack_subsets.py --dataset cityscapes` (đọc `cityscapes_root` và `pack_output_dir` trong `paths_local.yaml`; chỉ val, chỉ `*_leftImg8bit.png` và `*_gtFine_labelIds.png`). Đã kiểm: 1.000 entry (500 ảnh + 500 nhãn), 1.191.016.726 byte, sha256 `f1bb82b0716110a6f200bff1d53630fef34fcc50ad219fe745ec62ec5a8832c7`, sha256 từng entry khớp nguồn, không entry nào chứa dấu `\`, giải nén ra 500 cặp ảnh-nhãn đọc được bằng `src/data/cityscapes_val.py`; gói hai lần cho cùng sha256 (trên một máy). B0 đã chạy trên dữ liệu giải nén từ hai zip này (Drive), một lần, trên Colab T4. Giới hạn: (a) chưa so sha256 của hai file zip trên Drive với bản gốc; (b) bước unzip dùng `-q` và lần chạy không có `set -e`, nên bằng chứng là đọc đủ ảnh (402 ảnh ACDC, 500 ảnh Cityscapes) và số khớp mốc, không phải log giải nén. Hash sau khi tải từ Drive: `sha256sum cityscapes_val.zip` hoặc `Get-FileHash cityscapes_val.zip -Algorithm SHA256`.
- Số liệu trên GPU khác RTX 3050: chỉ có hai số B0 trên T4 (một lần chạy mỗi số, trong |Δ| ≤ 0.001 so với mốc); chưa có số nào cho B1 hay huấn luyện.
- Cận dưới trong `requirements.txt` (torch>=2.0, numpy>=1.24, …) suy từ API mã dùng: kiểm tại bộ phiên bản T4 đã ghi (pytest 8.4.2 và psutil 5.9.5 thấp hơn lock vẫn pass); **chưa kiểm** ở các bản gần cận dưới (ví dụ pytest 7.x, psutil 5.1, torch 2.0).
- B2, B3, P chưa có mã.
