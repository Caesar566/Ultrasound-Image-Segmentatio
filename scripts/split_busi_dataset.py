from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split
import pandas as pd


DATA_ROOT = Path("data/Dataset_BUSI_with_GT")
OUT_DIR = Path("splits")
CLASSES = ["benign", "malignant"]  # 第一个 baseline 建议先不用 normal


def is_image_file(path: Path):
    return path.suffix.lower() in [".png", ".jpg", ".jpeg"]


def is_mask_file(path: Path):
    return "_mask" in path.stem


def get_base_name(path: Path):
    stem = path.stem
    if "_mask" in stem:
        stem = stem.split("_mask")[0]
    return stem


def collect_samples():
    rows = []

    for cls in CLASSES:
        cls_dir = DATA_ROOT / cls
        files = [p for p in cls_dir.iterdir() if is_image_file(p)]

        images = []
        masks_by_base = defaultdict(list)

        for p in files:
            if is_mask_file(p):
                base = get_base_name(p)
                masks_by_base[base].append(p)
            else:
                images.append(p)

        for img_path in sorted(images):
            base = get_base_name(img_path)
            mask_paths = sorted(masks_by_base.get(base, []))

            if len(mask_paths) == 0:
                print(f"[警告] 没有找到 mask: {img_path}")
                continue

            rows.append({
                "image": str(img_path),
                "masks": "|".join(str(p) for p in mask_paths),
                "class": cls,
            })

    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = collect_samples()

    print("总样本数:", len(df))
    print(df["class"].value_counts())

    train_df, temp_df = train_test_split(
        df,
        test_size=0.3,
        random_state=42,
        stratify=df["class"],
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=42,
        stratify=temp_df["class"],
    )

    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    print("\n划分完成:")
    print(f"train: {len(train_df)}")
    print(f"val  : {len(val_df)}")
    print(f"test : {len(test_df)}")

    print("\ntrain 类别分布:")
    print(train_df["class"].value_counts())

    print("\nval 类别分布:")
    print(val_df["class"].value_counts())

    print("\ntest 类别分布:")
    print(test_df["class"].value_counts())


if __name__ == "__main__":
    main()