from pathlib import Path
from collections import defaultdict
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in [".png", ".jpg", ".jpeg"]


def is_mask_file(path: Path) -> bool:
    return "_mask" in path.stem


def get_base_name(path: Path) -> str:
    """
    示例：
    benign (1).png        -> benign (1)
    benign (1)_mask.png   -> benign (1)
    benign (1)_mask_1.png -> benign (1)
    """
    stem = path.stem
    if "_mask" in stem:
        stem = stem.split("_mask")[0]
    return stem


def collect_samples(data_root: Path, classes: list[str]) -> list[dict]:
    samples = []

    for cls in classes:
        cls_dir = data_root / cls

        if not cls_dir.exists():
            print(f"[警告] 找不到类别目录: {cls_dir}")
            continue

        files = [p for p in cls_dir.iterdir() if is_image_file(p)]

        images = []
        masks_by_base = defaultdict(list)

        for file_path in files:
            if is_mask_file(file_path):
                base = get_base_name(file_path)
                masks_by_base[base].append(file_path)
            else:
                images.append(file_path)

        for image_path in sorted(images):
            base = get_base_name(image_path)
            mask_paths = sorted(masks_by_base.get(base, []))

            samples.append(
                {
                    "class": cls,
                    "image": image_path,
                    "masks": mask_paths,
                }
            )

    return samples


def load_merged_mask(mask_paths: list[Path], target_shape: tuple[int, int]) -> np.ndarray:
    """
    将同一张图像对应的多个 mask 合并成一个二值 mask。
    如果没有 mask，则返回全黑 mask。
    """
    h, w = target_shape
    merged = np.zeros((h, w), dtype=np.uint8)

    for mask_path in mask_paths:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            print(f"[警告] mask 读取失败: {mask_path}")
            continue

        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        merged = np.maximum(merged, mask)

    merged = (merged > 0).astype(np.uint8) * 255
    return merged


def create_preview(
    samples: list[dict],
    save_dir: Path,
    max_samples: int = 20,
    only_with_mask: bool = True,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)

    if only_with_mask:
        samples = [s for s in samples if len(s["masks"]) > 0]

    samples = samples[:max_samples]

    if len(samples) == 0:
        print("[错误] 没有可用于生成预览图的样本")
        return

    for idx, sample in enumerate(samples):
        image_path = sample["image"]
        mask_paths = sample["masks"]
        cls = sample["class"]

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            print(f"[警告] 图像读取失败: {image_path}")
            continue

        mask = load_merged_mask(mask_paths, image.shape)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].imshow(image, cmap="gray")
        axes[0].set_title(f"Image\n{cls}")

        axes[1].imshow(mask, cmap="gray")
        axes[1].set_title("Mask")

        axes[2].imshow(image, cmap="gray")
        axes[2].imshow(mask, alpha=0.35, cmap="Reds")
        axes[2].set_title("Overlay")

        for ax in axes:
            ax.axis("off")

        save_path = save_dir / f"preview_{idx:03d}_{cls}.png"

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

        print(f"[保存] {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Create BUSI image-mask preview figures."
    )

    parser.add_argument(
        "--data-root",
        type=str,
        default="data/Dataset_BUSI_with_GT",
        help="BUSI 数据集根目录",
    )

    parser.add_argument(
        "--save-dir",
        type=str,
        default="results/preview",
        help="预览图保存目录",
    )

    parser.add_argument(
        "--classes",
        nargs="+",
        default=["benign", "malignant"],
        help="需要生成预览图的类别，例如 benign malignant normal",
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=20,
        help="最多生成多少张预览图",
    )

    parser.add_argument(
        "--include-empty-mask",
        action="store_true",
        help="是否包含没有 mask 的样本。默认不包含。",
    )

    args = parser.parse_args()

    data_root = Path(args.data_root)
    save_dir = Path(args.save_dir)

    samples = collect_samples(data_root, args.classes)

    print("=" * 60)
    print(f"数据集路径: {data_root}")
    print(f"保存路径: {save_dir}")
    print(f"类别: {args.classes}")
    print(f"收集到样本数: {len(samples)}")
    print("=" * 60)

    create_preview(
        samples=samples,
        save_dir=save_dir,
        max_samples=args.max_samples,
        only_with_mask=not args.include_empty_mask,
    )


if __name__ == "__main__":
    main()