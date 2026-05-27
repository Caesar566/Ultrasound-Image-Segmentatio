from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from datasets.busi_dataset import BUSIDataset


def main():
    dataset = BUSIDataset(
        csv_path="splits/train.csv",
        image_size=256,
        is_train=True,
    )

    print(f"Dataset size: {len(dataset)}")

    sample = dataset[0]

    image = sample["image"]
    mask = sample["mask"]

    print("Single sample:")
    print("image shape:", image.shape)
    print("mask shape :", mask.shape)
    print("image dtype:", image.dtype)
    print("mask dtype :", mask.dtype)
    print("mask min/max:", mask.min().item(), mask.max().item())
    print("class:", sample["class"])
    print("image path:", sample["image_path"])

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=2,
    )

    batch = next(iter(loader))

    print("\nBatch:")
    print("image batch shape:", batch["image"].shape)
    print("mask batch shape :", batch["mask"].shape)

    assert batch["image"].shape == torch.Size([4, 3, 256, 256])
    assert batch["mask"].shape == torch.Size([4, 1, 256, 256])

    print("\nDataset 测试通过！")


if __name__ == "__main__":
    main()