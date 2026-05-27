from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from datasets.busi_dataset import BUSIDataset


def denormalize(image):
    """
    image: torch.Tensor, shape [3, H, W]
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    image = image.clone()

    for c in range(3):
        image[c] = image[c] * std[c] + mean[c]

    image = image.clamp(0, 1)
    image = image.permute(1, 2, 0).numpy()

    return image


def main():
    dataset = BUSIDataset(
        csv_path="splits/train.csv",
        image_size=256,
        is_train=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=2,
    )

    batch = next(iter(loader))

    images = batch["image"]
    masks = batch["mask"]
    classes = batch["class"]

    fig, axes = plt.subplots(8, 3, figsize=(9, 24))

    for i in range(8):
        image = denormalize(images[i])
        mask = masks[i, 0].numpy()

        axes[i, 0].imshow(image)
        axes[i, 0].set_title(f"Image: {classes[i]}")

        axes[i, 1].imshow(mask, cmap="gray")
        axes[i, 1].set_title("Mask")

        axes[i, 2].imshow(image)
        axes[i, 2].imshow(mask, cmap="Reds", alpha=0.35)
        axes[i, 2].set_title("Overlay")

        for j in range(3):
            axes[i, j].axis("off")

    plt.tight_layout()
    plt.savefig("results/dataset_aug_preview.png", dpi=150)
    plt.close()

    print("已保存: results/dataset_aug_preview.png")


if __name__ == "__main__":
    main()