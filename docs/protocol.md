# Giao thức tiền xử lý và đánh giá

Tài liệu mô tả cách code trong repo xử lý ảnh/nhãn và tính chỉ số. Chia hai nhóm:
(a) lấy từ repo gốc CoinCheung/BiSeNet (file tham khảo đặt ở `third_party_ref/`, không commit);
(b) quy ước của nhóm (khác hoặc bổ sung so với repo gốc).

## Thuật ngữ

- **train / valid của nhóm:** chia từ ACDC train theo lần quay (`splits/acdc_train.txt`, `splits/acdc_valid.txt`); dùng để huấn luyện và chọn cấu hình.
- **test:** ACDC val chính thức (406 ảnh), chạy một lần ở đánh giá cuối. `splits/acdc_test_clean.txt` (267 ảnh) là tập con có lần quay không trùng với train, dùng cho phân tích phụ.

## (a) Lấy từ repo gốc

| Mục | Nội dung | Nguồn |
|---|---|---|
| Đọc ảnh | `cv2.imread` ra BGR, đảo kênh `[:, :, ::-1]` thành RGB | `base_dataset.py:51` |
| Đọc nhãn | `cv2.imread(..., 0)` (xám 8-bit) | `base_dataset.py:52` |
| Chuẩn hoá | chia 255, rồi `(x - mean) / std`, mean/std theo thứ tự RGB | `transform_cv2.py:144, 152-157` |
| mean / std | `[0.3257, 0.3690, 0.3223]` / `[0.2112, 0.2148, 0.2115]` | `bisenetv2_city.py:17-18` |
| Ignore label | 255 | `cityscapes_cv2.py:64` |
| Số lớp | 19 | `bisenetv2_city.py:5` |
| Train: thứ tự | RandomResizedCrop, hflip, ColorJitter, ToTensor | `transform_cv2.py:177-186` |
| Train: scale, crop | scale ngẫu nhiên đều trong [0.25, 2.0] nhân kích thước ảnh gốc; crop 512x1024; ảnh bilinear, nhãn nearest; pad ảnh 0, nhãn 255 | `bisenetv2_city.py:15-16`, `transform_cv2.py:49-71` |
| Train: ColorJitter | brightness/contrast/saturation 0.4 (có trong repo gốc) | `transform_cv2.py:180-184` |
| Eval: transform | chỉ ToTensor (RGB, /255, chuẩn hoá), không crop, không resize | `transform_cv2.py:193-199` |
| Eval: kích thước vào mô hình | cả ảnh, làm tròn mỗi chiều lên bội của 32, resize bilinear `align_corners=True` | `evaluate.py:28-29, 155-158` |
| Eval: sau mô hình | upsample logits bilinear (`align_corners=True`) về cỡ nhãn gốc, rồi argmax; nhãn không bị resize | `evaluate.py:150, 161-164, 172` |
| Eval: loại | repo gốc còn có eval multi-scale, flip, sliding-window; nhóm không dùng | `evaluate.py:180-285, 358-392` |
| Cityscapes: ánh xạ nhãn | bảng `labels_info`, `id` sang `trainId`, ignore 255 | `cityscapes_cv2.py:17-70` |

Đã xác nhận: eval của repo gốc lấy dataloader qua `get_data_loader(cfg, mode='val')`
(`evaluate.py:309`); ở `mode='val'` hàm dùng `T.TransformationVal(cfg.img_mean, cfg.img_std)`
(`get_dataloader.py:27`), chính là transform ở `transform_cv2.py:193-199` (chỉ ToTensor: RGB, chia
255, chuẩn hoá, không crop, không resize). Dataset được tạo bằng `eval(cfg.dataset)(cfg.im_root,
annpath, trans_func=trans_func, mode=mode)` (`get_dataloader.py:39-40`) và `BaseDataset.__getitem__`
chỉ áp `trans_func` (`base_dataset.py:45-47`). Batch size eval là `cfg.eval_ims_per_gpu` = 2
(`get_dataloader.py:28`, `bisenetv2_city.py:22`), không xáo trộn, không bỏ batch cuối
(`get_dataloader.py:30-31`).

## (b) Quy ước

| Mục | Quy ước | Khác repo gốc ở đâu |
|---|---|---|
| IoU | `TP / (TP + FP + FN)`; confusion matrix cộng dồn trên toàn split (không tính theo từng ảnh); mIoU = nanmean chỉ trên lớp có `TP+FP+FN > 0`; báo thêm IoU từng lớp và số lớp tham gia mean | repo gốc dùng `tps / (tps + fps + fns + 1)` (`evaluate.py:93`) |
| `align_corners` | `True` cho resize đầu vào và upsample logits | giống repo gốc (`evaluate.py:157-158, 162-163`) |
| Làm tròn bội 32 | giữ như repo gốc; khoá `eval_round_divisor` | giống repo gốc (`evaluate.py:28-29`) |
| Augmentation train | hflip p=0.5 + random-scale-crop (scale 0.25-2.0, crop 512x1024). hflip viết lại logic thẳng (lật khi `random < p`); xác suất vẫn 0.5 | logic hflip của gốc đảo (`transform_cv2.py:81`) |
| ColorJitter | **tắt mặc định**, có công tắc trong config. Lý do là giả thuyết chưa đo: jitter màu/độ sáng có thể xoá tín hiệu điều kiện thời tiết | repo gốc bật (`transform_cv2.py:180-184`) |
| Định dạng | ảnh `[3,H,W]` float32 (RGB); nhãn `[H,W]` int64 | repo gốc trả nhãn `[1,H,W]` (`base_dataset.py:48`) |
| Nhãn ACDC | dùng thẳng `*_gt_labelTrainIds.png` (19 lớp + 255) | không cần `lb_map` |
| Seed và loader | RNG riêng cho dataset; `DataLoader` có `generator` và `worker_init_fn` theo seed; augmentation phụ thuộc `num_workers`, nên ghi `num_workers` vào config và log mỗi lần chạy | |
| Tập test | chỉ chạy một lần ở đánh giá cuối; dataset có guard chặn nạp danh sách test (`acdc_test_clean.txt`) hoặc đường dẫn có thư mục `val`/`test` trừ khi `allow_test=True`. Guard chỉ chặn vô tình, không chống cố ý | |
| Giao thức đánh giá chung | single-scale, không flip, cùng độ phân giải cho mọi phương pháp, ignore 255 | |

## Độ phân giải eval

Ảnh được đưa vào mạng ở kích thước gốc, làm tròn mỗi chiều lên bội của 32 (ACDC 1080x1920 thành 1088x1920; Cityscapes 1024x2048 giữ nguyên). Khoá `data.eval_size` trong `configs/base.yaml` là `native`. Cùng quy tắc cho mọi phương pháp. Logits được upsample về kích thước nhãn gốc trước khi argmax.
