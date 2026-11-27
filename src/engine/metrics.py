"""Confusion matrix và IoU chuẩn TP/(TP+FP+FN), khác third_party_ref/evaluate.py:93 (có "+1" ở mẫu số).

Cộng dồn confusion matrix trên toàn split; mIoU = nanmean chỉ trên lớp có TP+FP+FN > 0."""
import torch


class ConfusionMatrix:
    def __init__(self, n_classes=19, ignore_label=255):
        self.n = n_classes
        self.ignore = ignore_label
        self.mat = torch.zeros((n_classes, n_classes), dtype=torch.int64)  # hàng = nhãn, cột = dự đoán

    @torch.no_grad()
    def update(self, preds, labels):
        preds, labels = preds.detach().cpu().long().flatten(), labels.detach().cpu().long().flatten()
        keep = labels != self.ignore
        preds, labels = preds[keep], labels[keep]
        if labels.numel() == 0:
            return
        if labels.min() < 0 or labels.max() >= self.n or preds.min() < 0 or preds.max() >= self.n:
            raise ValueError("Giá trị nhãn/dự đoán ngoài [0, n_classes) (ngoài ignore_label)")
        self.mat += torch.bincount(labels * self.n + preds, minlength=self.n ** 2).view(self.n, self.n)

    def compute(self):
        m = self.mat.double()
        tp = m.diag()
        fp = m.sum(dim=0) - tp
        fn = m.sum(dim=1) - tp
        denom = tp + fp + fn
        present = denom > 0
        iou = torch.full_like(tp, float("nan"))
        iou[present] = tp[present] / denom[present]
        return {
            "miou": float(torch.nanmean(iou)) if present.any() else float("nan"),
            "iou": [float(x) for x in iou],            # nan = lớp vắng mặt (TP+FP+FN = 0)
            "n_classes_in_mean": int(present.sum()),
            "pixel_acc": float(tp.sum() / m.sum()) if m.sum() > 0 else float("nan"),
        }
