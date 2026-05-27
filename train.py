from pathlib import Path
import sys
import argparse
import random
import numpy as np

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets.busi_dataset import BUSIDataset
from models.build_model import build_model
from utils.losses import BCEDiceLoss
from utils.metrics import binary_segmentation_metrics


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_precision = 0.0
    total_recall = 0.0

    pbar = tqdm(loader, desc="Train", leave=False)

    for batch_idx, batch in enumerate(pbar):
        if batch_idx == 0:
            print("[Train] 成功进入第一个训练 batch", flush=True)

        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        if batch_idx == 0:
            print(f"[Train] images shape: {images.shape}", flush=True)
            print(f"[Train] masks shape : {masks.shape}", flush=True)
            print("[Train] 数据已移动到 GPU/CPU", flush=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            if batch_idx == 0:
                print("[Train] 使用 AMP 前向传播", flush=True)

            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = criterion(logits, masks)

            if batch_idx == 0:
                print("[Train] 第一次 forward 完成", flush=True)
                print(f"[Train] logits shape: {logits.shape}", flush=True)
                print(f"[Train] loss: {loss.item():.4f}", flush=True)

            scaler.scale(loss).backward()

            if batch_idx == 0:
                print("[Train] 第一次 backward 完成", flush=True)

            scaler.step(optimizer)
            scaler.update()

        else:
            if batch_idx == 0:
                print("[Train] 使用普通 FP32 前向传播", flush=True)

            logits = model(images)
            loss = criterion(logits, masks)

            if batch_idx == 0:
                print("[Train] 第一次 forward 完成", flush=True)
                print(f"[Train] logits shape: {logits.shape}", flush=True)
                print(f"[Train] loss: {loss.item():.4f}", flush=True)

            loss.backward()

            if batch_idx == 0:
                print("[Train] 第一次 backward 完成", flush=True)

            optimizer.step()

        metrics = binary_segmentation_metrics(logits.detach(), masks.detach())

        total_loss += loss.item()
        total_dice += metrics["dice"]
        total_iou += metrics["iou"]
        total_precision += metrics["precision"]
        total_recall += metrics["recall"]

        pbar.set_postfix(
            {
                "loss": f"{loss.item():.4f}",
                "dice": f"{metrics['dice']:.4f}",
                "iou": f"{metrics['iou']:.4f}",
            }
        )

    num_batches = len(loader)

    return {
        "loss": total_loss / num_batches,
        "dice": total_dice / num_batches,
        "iou": total_iou / num_batches,
        "precision": total_precision / num_batches,
        "recall": total_recall / num_batches,
    }


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_precision = 0.0
    total_recall = 0.0

    pbar = tqdm(loader, desc="Val", leave=False)

    for batch_idx, batch in enumerate(pbar):
        if batch_idx == 0:
            print("[Val] 成功进入第一个验证 batch", flush=True)

        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        if batch_idx == 0:
            print(f"[Val] images shape: {images.shape}", flush=True)
            print(f"[Val] masks shape : {masks.shape}", flush=True)

        logits = model(images)
        loss = criterion(logits, masks)

        if batch_idx == 0:
            print("[Val] 第一次验证 forward 完成", flush=True)
            print(f"[Val] logits shape: {logits.shape}", flush=True)
            print(f"[Val] loss: {loss.item():.4f}", flush=True)
        metrics = binary_segmentation_metrics(logits, masks)

        total_loss += loss.item()
        total_dice += metrics["dice"]
        total_iou += metrics["iou"]
        total_precision += metrics["precision"]
        total_recall += metrics["recall"]

        pbar.set_postfix(
            {
                "loss": f"{loss.item():.4f}",
                "dice": f"{metrics['dice']:.4f}",
                "iou": f"{metrics['iou']:.4f}",
            }
        )

    num_batches = len(loader)

    return {
        "loss": total_loss / num_batches,
        "dice": total_dice / num_batches,
        "iou": total_iou / num_batches,
        "precision": total_precision / num_batches,
        "recall": total_recall / num_batches,
    }


def save_checkpoint(
    save_path: Path,
    model,
    optimizer,
    epoch: int,
    best_dice: float,
    args,
):
    save_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "best_dice": best_dice,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
        },
        save_path,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train-csv", type=str, default="splits/train.csv")
    parser.add_argument("--val-csv", type=str, default="splits/val.csv")

    parser.add_argument("--model-name", type=str, default="unet")
    parser.add_argument("--encoder-name", type=str, default="resnet34")
    parser.add_argument("--encoder-weights", type=str, default="imagenet")
    parser.add_argument("--local-encoder-weight-path", type=str, default=None,
    help="本地 encoder 预训练权重路径，例如 ~/.cache/torch/hub/checkpoints/resnet34-b627a593.pth",
    )

    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--log-dir", type=str, default="results/logs")

    args = parser.parse_args()

    print("=" * 80, flush=True)
    print("[Step 1] 读取命令行参数完成", flush=True)
    print(args, flush=True)
    print("=" * 80, flush=True)

    print("[Step 2] 设置随机种子...", flush=True)
    set_seed(args.seed)
    print("[Step 2] 随机种子设置完成", flush=True)

    print("[Step 3] 检查设备...", flush=True)
    device = get_device()
    print(f"[Step 3] Using device: {device}", flush=True)

    if device.type == "cuda":
        print(f"[CUDA] GPU 名称: {torch.cuda.get_device_name(0)}", flush=True)
        print(
            f"[CUDA] 显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB",
            flush=True,
        )

    print("[Step 4] 正在创建训练集 Dataset...", flush=True)
    train_dataset = BUSIDataset(
        csv_path=args.train_csv,
        image_size=args.image_size,
        is_train=True,
    )
    print(f"[Step 4] 训练集创建完成，样本数: {len(train_dataset)}", flush=True)

    print("[Step 5] 正在创建验证集 Dataset...", flush=True)
    val_dataset = BUSIDataset(
        csv_path=args.val_csv,
        image_size=args.image_size,
        is_train=False,
    )
    print(f"[Step 5] 验证集创建完成，样本数: {len(val_dataset)}", flush=True)

    print("[Step 6] 正在测试读取一个训练样本...", flush=True)
    sample = train_dataset[0]
    print("[Step 6] 单样本读取成功", flush=True)
    print(f"image shape: {sample['image'].shape}", flush=True)
    print(f"mask shape : {sample['mask'].shape}", flush=True)
    print(f"class      : {sample['class']}", flush=True)
    print(f"image path : {sample['image_path']}", flush=True)

    print("[Step 7] 正在创建 DataLoader...", flush=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if device.type == "cuda" else False,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if device.type == "cuda" else False,
        drop_last=False,
    )

    print("[Step 7] DataLoader 创建完成", flush=True)
    print(f"train batches: {len(train_loader)}", flush=True)
    print(f"val batches  : {len(val_loader)}", flush=True)

    print("[Step 8] 正在测试读取一个 batch...", flush=True)
    batch = next(iter(train_loader))
    print("[Step 8] 一个 batch 读取成功", flush=True)
    print(f"batch image shape: {batch['image'].shape}", flush=True)
    print(f"batch mask shape : {batch['mask'].shape}", flush=True)

    print("[Step 9] 正在构建模型...", flush=True)
    print(
        f"model={args.model_name}, encoder={args.encoder_name}, weights={args.encoder_weights}",
        flush=True,
    )

    encoder_weights = None if args.encoder_weights.lower() in ["none", "null"] else args.encoder_weights

    model = build_model(
        model_name=args.model_name,
        encoder_name=args.encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
        local_encoder_weight_path=args.local_encoder_weight_path,
    )

    print("[Step 9] 模型构建完成", flush=True)

    print("[Step 10] 正在将模型移动到设备...", flush=True)
    model = model.to(device)
    print("[Step 10] 模型已移动到设备", flush=True)

    print("[Step 11] 正在创建 loss / optimizer / scheduler...", flush=True)

    criterion = BCEDiceLoss(
        bce_weight=0.5,
        dice_weight=0.5,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
    )

    print("[Step 11] loss / optimizer / scheduler 创建完成", flush=True)

    run_name = f"{args.model_name}_{args.encoder_name}_{args.image_size}"
    print(f"[Step 12] run_name: {run_name}", flush=True)

    print("[Step 13] 正在创建 TensorBoard writer...", flush=True)
    writer = SummaryWriter(log_dir=str(Path(args.log_dir) / run_name))
    print(f"[Step 13] TensorBoard 日志目录: {Path(args.log_dir) / run_name}", flush=True)

    print("[Step 14] 正在创建 AMP scaler...", flush=True)
    scaler = torch.cuda.amp.GradScaler() if args.use_amp and device.type == "cuda" else None
    print(f"[Step 14] AMP: {'启用' if scaler is not None else '未启用'}", flush=True)

    best_dice = 0.0

    best_ckpt_path = Path(args.save_dir) / run_name / "best.pth"
    last_ckpt_path = Path(args.save_dir) / run_name / "last.pth"

    print("=" * 80, flush=True)
    print("[Step 15] 准备开始训练", flush=True)
    print(f"epochs      : {args.epochs}", flush=True)
    print(f"batch size  : {args.batch_size}", flush=True)
    print(f"image size  : {args.image_size}", flush=True)
    print(f"lr          : {args.lr}", flush=True)
    print(f"num_workers : {args.num_workers}", flush=True)
    print(f"best ckpt   : {best_ckpt_path}", flush=True)
    print("=" * 80, flush=True)

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch [{epoch}/{args.epochs}]")

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
        )

        val_metrics = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step(val_metrics["dice"])

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Train | "
            f"Loss: {train_metrics['loss']:.4f} | "
            f"Dice: {train_metrics['dice']:.4f} | "
            f"IoU: {train_metrics['iou']:.4f} | "
            f"Precision: {train_metrics['precision']:.4f} | "
            f"Recall: {train_metrics['recall']:.4f}"
        )

        print(
            f"Val   | "
            f"Loss: {val_metrics['loss']:.4f} | "
            f"Dice: {val_metrics['dice']:.4f} | "
            f"IoU: {val_metrics['iou']:.4f} | "
            f"Precision: {val_metrics['precision']:.4f} | "
            f"Recall: {val_metrics['recall']:.4f}"
        )

        print(f"LR: {current_lr:.8f}")

        writer.add_scalar("Loss/train", train_metrics["loss"], epoch)
        writer.add_scalar("Loss/val", val_metrics["loss"], epoch)

        writer.add_scalar("Dice/train", train_metrics["dice"], epoch)
        writer.add_scalar("Dice/val", val_metrics["dice"], epoch)

        writer.add_scalar("IoU/train", train_metrics["iou"], epoch)
        writer.add_scalar("IoU/val", val_metrics["iou"], epoch)

        writer.add_scalar("Precision/train", train_metrics["precision"], epoch)
        writer.add_scalar("Precision/val", val_metrics["precision"], epoch)

        writer.add_scalar("Recall/train", train_metrics["recall"], epoch)
        writer.add_scalar("Recall/val", val_metrics["recall"], epoch)

        writer.add_scalar("LR", current_lr, epoch)

        save_checkpoint(
            save_path=last_ckpt_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_dice=best_dice,
            args=args,
        )

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]

            save_checkpoint(
                save_path=best_ckpt_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_dice=best_dice,
                args=args,
            )

            print(f"保存最佳模型: {best_ckpt_path}")
            print(f"Best Val Dice: {best_dice:.4f}")

    writer.close()

    print("\n训练完成")
    print(f"最佳验证集 Dice: {best_dice:.4f}")
    print(f"最佳模型路径: {best_ckpt_path}")


if __name__ == "__main__":
    main()