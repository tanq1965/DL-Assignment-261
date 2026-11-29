"""Ảnh ACDC KHÔNG nhãn (cho ước lượng thống kê BN, AdaBN): không đọc file nhãn nào.

Cùng _imread (cv2, BGR -> RGB) và EvalTransform như ACDCDataset ở chế độ eval, nên tensor ảnh bằng hệt
(nhãn giả toàn 0 chỉ để dùng lại ToTensor, bị bỏ đi). Thứ tự = thứ tự dòng trong list. Guard ACDC giữ nguyên
(chặn tên list test và đường dẫn có phần tử val/test), không có tuỳ chọn allow_test.
"""
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset

from src.data.acdc_dataset import _imread, check_test_guard
from src.data.transforms import EvalTransform


class ACDCUnlabeled(Dataset):
    def __init__(self, root, list_path, data_cfg):
        self.root = Path(root)
        with open(list_path, encoding="utf-8") as f:
            self.rgb_paths = [l.strip() for l in f if l.strip()]
        check_test_guard(self.root, Path(list_path).name, self.rgb_paths, allow_test=False)
        self.rgb_paths = [p.replace("\\", "/") for p in self.rgb_paths]
        self.transform = EvalTransform(data_cfg)

    def reseed(self, seed):  # tương thích make_loader; không có ngẫu nhiên
        pass

    def __len__(self):
        return len(self.rgb_paths)

    def __getitem__(self, idx):
        im = _imread(self.root / self.rgb_paths[idx], cv2.IMREAD_COLOR)[:, :, ::-1].copy()  # BGR -> RGB
        x, _ = self.transform(im, np.zeros(im.shape[:2], dtype=np.uint8), None)  # nhãn giả, bỏ đi
        return x
