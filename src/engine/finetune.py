"""Huấn luyện B2 (chỉ affine của 54 BN trên đường forward) và B3 (chỉ SegmentHead chính), backbone đóng băng.

KHUNG RỖNG (pha 1: chỉ để test import được). Mã thật viết ở pha 2.
"""
METHODS = ("b2", "b3")


def _todo(*a, **k):
    raise NotImplementedError("chưa viết (pha 2)")


expected_trainable_names = _todo   # (net, method) -> set tên tham số được train
select_trainable = _todo           # (net, method) -> list tên; đặt requires_grad
set_modes = _todo                  # (net, method) -> dict mô tả chế độ (ghi log/metrics)
forward_logits = _todo             # (net, x, method) -> logits chính [N,19,H,W]
make_optimizer = _todo             # (net, method, lr) -> torch.optim.Adam (wd 0) chỉ trên tham số train
set_lr = _todo                     # (opt, lr)
poly_lr = _todo                    # (lr0, it, max_it, power=0.9) -> lr
steps_per_epoch = _todo            # (n_images, batch_size) -> số bước mỗi epoch
max_iters = _todo                  # (epochs, n_images, batch_size) -> tổng số bước
epoch_seed = _todo                 # (seed, epoch) -> seed cho DataLoader của epoch đó
epoch_loader = _todo               # (ds, batch_size, seed, epoch, num_workers) -> DataLoader
train_step = _todo                 # (net, method, opt, x, y, ignore_label) -> loss (float)
run_id = _todo                     # (method, lr, seed) -> tên run cố định
trainable_state = _todo            # (net, method) -> dict tensor cần lưu (tham số train + buffer thay đổi)
load_finetuned = _todo             # (net, state, method) -> nạp strict theo tập khoá của phương pháp
checkpoint_state = _todo           # (net, opt, method, step, epoch, extra=None) -> dict để resume
restore_checkpoint = _todo         # (net, opt, ckpt, method) -> dict (step, epoch, extra)
save_atomic = _todo                # (obj, path) -> ghi file tạm rồi đổi tên
overfit_verdict = _todo            # (method, loss_first, loss_last) -> bool theo ngưỡng D-025
train_loop = _todo               # (net, method, train_ds, out_dir, evaluate, *, lr, seed, epochs, eval_epochs, batch_size,
                                 #  num_workers, ignore_label, device, gpu, runtime_versions, stop_after_epoch=None, log=None)
