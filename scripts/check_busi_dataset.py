from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict


DATA_ROOT = Path("data/Dataset_BUSI_with_GT")
CLASSES = ["benign", "malignant", "normal"]


def is_image_file(path: Path):
    return path.suffix.lower() in [".png", ".jpg", ".jpeg"]


def is_mask_file(path: Path):
    return "_mask" in path.stem


def get_base_name(path: Path):
    """
    示例：
    benign (1).png -> benign (1)
    benign (1)_mask.png -> benign (1)
    benign (1)_mask_1.png -> benign (1)
    """
    stem = path.stem
    if "_mask" in stem:
        stem = stem.split("_mask")[0]
    return stem


def collect_samples():
    samples = []

    for cls in CLASSES:
        cls_dir = DATA_ROOT / cls
        if not cls_dir.exists():
            print(f"[警告] 找不到目录: {cls_dir}")
            continue

        files = [p for p in cls_dir.iterdir() if is_image_file(p)]

        images = []
        masks_by_base = defaultdict(list)

        for p in files:
            if is_mask_file(p):
                base = get_base_name(p)
                masks_by_base[base].append(p)
            else:
                images.append(p)

        for img_path in images:
            base = get_base_name(img_path)
            mask_paths = sorted(masks_by_base.get(base, []))
            samples.append({
                "class": cls,
                "image": img_path,
                "masks": mask_paths,
            })

    return samples


def load_merged_mask(mask_paths, target_shape):
    """
    多个 mask 时进行合并。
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


def main():
    samples = collect_samples()

    print("=" * 60)
    print(f"总样本数: {len(samples)}")

    class_count = defaultdict(int)
    no_mask_count = defaultdict(int)
    multi_mask_count = defaultdict(int)

    for s in samples:
        cls = s["class"]
        class_count[cls] += 1

        if len(s["masks"]) == 0:
            no_mask_count[cls] += 1

        if len(s["masks"]) > 1:
            multi_mask_count[cls] += 1

    print("\n各类别图像数量:")
    for cls in CLASSES:
        print(f"{cls:10s}: {class_count[cls]}")

    print("\n没有 mask 的样本数量:")
    for cls in CLASSES:
        print(f"{cls:10s}: {no_mask_count[cls]}")

    print("\n存在多个 mask 的样本数量:")
    for cls in CLASSES:
        print(f"{cls:10s}: {multi_mask_count[cls]}")

    print("=" * 60)



if __name__ == "__main__":
    main()