from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class BUSIDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        image_size: int = 256,
        is_train: bool = True,
    ):
        self.csv_path = Path(csv_path)
        self.image_size = image_size
        self.is_train = is_train

        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV 文件不存在: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)

        required_columns = {"image", "masks", "class"}
        missing_columns = required_columns - set(self.df.columns)

        if missing_columns:
            raise ValueError(f"CSV 缺少必要列: {missing_columns}")

        self.transform = self._build_transform()

    def _build_transform(self):
        if self.is_train:
            return A.Compose(
                [
                    A.Resize(self.image_size, self.image_size),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.2),
                    A.Rotate(limit=15, p=0.5),
                    A.RandomBrightnessContrast(p=0.3),
                    A.Normalize(
                        mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225),
                    ),
                    ToTensorV2(),
                ]
            )
        else:
            return A.Compose(
                [
                    A.Resize(self.image_size, self.image_size),
                    A.Normalize(
                        mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225),
                    ),
                    ToTensorV2(),
                ]
            )

    def __len__(self):
        return len(self.df)

    def _read_image(self, image_path: str):
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise FileNotFoundError(f"图像读取失败: {image_path}")

        # 灰度图复制成 3 通道，方便使用 ImageNet 预训练 encoder
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        return image

    def _read_merged_mask(self, mask_paths: str, target_shape):
        h, w = target_shape
        merged_mask = np.zeros((h, w), dtype=np.uint8)

        for mask_path in str(mask_paths).split("|"):
            mask_path = mask_path.strip()

            if not mask_path:
                continue

            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            if mask is None:
                raise FileNotFoundError(f"mask 读取失败: {mask_path}")

            if mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

            merged_mask = np.maximum(merged_mask, mask)

        # 转成 0/1 二值 mask
        merged_mask = (merged_mask > 0).astype(np.float32)

        return merged_mask

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image_path = row["image"]
        mask_paths = row["masks"]

        image = self._read_image(image_path)
        mask = self._read_merged_mask(mask_paths, image.shape[:2])

        transformed = self.transform(image=image, mask=mask)

        image = transformed["image"]
        mask = transformed["mask"]

        # mask shape: [H, W] -> [1, H, W]
        mask = mask.unsqueeze(0).float()

        return {
            "image": image.float(),
            "mask": mask,
            "image_path": image_path,
            "class": row["class"],
        }