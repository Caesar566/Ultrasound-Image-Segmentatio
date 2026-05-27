from pathlib import Path
import sys
import argparse
import random

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets.busi_dataset import BUSIDataset
from models.build_model import build_model
from utils.metrics import binary_segmentation_metrics


def denormalize(image: torch.Tensor) -> np.ndarray:
    """
    image: torch.Tensor, shape [3, H, W]
    return: numpy image, shape [H, W, 3], range [0, 1]
    """
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image = image.cpu() * std + mean
    image = image.clamp(0, 1)
    image = image.permute(1, 2, 0).numpy()

    return image


def load_checkpoint(model, ckpt_path: str, device):
    ckpt_path = Path(ckpt_path)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"找不到模型权重文件: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])

    print("=" * 80)
    print(f"已加载模型权重: {ckpt_path}")
    print(f"checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"checkpoint best_dice: {checkpoint.get('best_dice', 'unknown')}")
    print("=" * 80)

    return model


@torch.no_grad()
def predict_and_save(
    model,
    loader,
    device,
    save_dir: Path,
    threshold: float = 0.5,
    max_samples: int = 30,
):
    model.eval()
    save_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = {
        "dice": [],
        "iou": [],
        "precision": [],
        "recall": [],
    }

    saved_count = 0

    pbar = tqdm(loader, desc="Predict")

    for batch_idx, batch in enumerate(pbar):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        logits = model(images)

        metrics = binary_segmentation_metrics(
            logits=logits,
            targets=masks,
            threshold=threshold,
        )

        for key in all_metrics:
            all_metrics[key].append(metrics[key])

        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()

        batch_size = images.size(0)

        for i in range(batch_size):
            if saved_count >= max_samples:
                continue

            image = denormalize(batch["image"][i])
            gt_mask = batch["mask"][i, 0].cpu().numpy()
            pred_mask = preds[i, 0].cpu().numpy()
            prob_map = probs[i, 0].cpu().numpy()

            image_path = batch["image_path"][i]
            cls_name = batch["class"][i]

            fig, axes = plt.subplots(1, 5, figsize=(18, 4))

            axes[0].imshow(image)
            axes[0].set_title(f"Image\n{cls_name}")

            axes[1].imshow(gt_mask, cmap="gray")
            axes[1].set_title("GT Mask")

            axes[2].imshow(prob_map, cmap="gray")
            axes[2].set_title("Pred Prob")

            axes[3].imshow(pred_mask, cmap="gray")
            axes[3].set_title(f"Pred Mask\nthr={threshold}")

            axes[4].imshow(image)
            axes[4].imshow(gt_mask, cmap="Greens", alpha=0.35)
            axes[4].imshow(pred_mask, cmap="Reds", alpha=0.35)
            axes[4].set_title("Overlay\nGreen=GT, Red=Pred")

            for ax in axes:
                ax.axis("off")

            image_name = Path(image_path).stem.replace(" ", "_")
            save_path = save_dir / f"{saved_count:03d}_{cls_name}_{image_name}.png"

            plt.tight_layout()
            plt.savefig(save_path, dpi=150)
            plt.close()

            saved_count += 1

    mean_metrics = {
        key: float(np.mean(values)) if len(values) > 0 else 0.0
        for key, values in all_metrics.items()
    }

    print("\n预测完成")
    print(f"保存预测图数量: {saved_count}")
    print(f"保存目录: {save_dir}")
    print("\n整体指标:")
    print(f"Dice     : {mean_metrics['dice']:.4f}")
    print(f"IoU      : {mean_metrics['iou']:.4f}")
    print(f"Precision: {mean_metrics['precision']:.4f}")
    print(f"Recall   : {mean_metrics['recall']:.4f}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--csv-path", type=str, default="splits/test.csv")
    parser.add_argument("--ckpt-path", type=str, default="checkpoints/unet_resnet34_256/best.pth")

    parser.add_argument("--model-name", type=str, default="unet")
    parser.add_argument("--encoder-name", type=str, default="resnet34")
    parser.add_argument("--encoder-weights", type=str, default="none")

    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int, default=30)
    parser.add_argument("--save-dir", type=str, default="results/predictions/unet_resnet34_256")

    args = parser.parse_args()

    print("=" * 80)
    print("Predict 配置:")
    print(args)
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = BUSIDataset(
        csv_path=args.csv_path,
        image_size=args.image_size,
        is_train=False,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if device.type == "cuda" else False,
    )

    print(f"Dataset size: {len(dataset)}")
    print(f"Batch number: {len(loader)}")

    encoder_weights = None if args.encoder_weights.lower() in ["none", "null"] else args.encoder_weights

    model = build_model(
        model_name=args.model_name,
        encoder_name=args.encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
    )

    model = model.to(device)

    model = load_checkpoint(
        model=model,
        ckpt_path=args.ckpt_path,
        device=device,
    )

    predict_and_save(
        model=model,
        loader=loader,
        device=device,
        save_dir=Path(args.save_dir),
        threshold=args.threshold,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()