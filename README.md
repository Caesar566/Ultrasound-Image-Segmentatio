# BUSI U-Net Ultrasound Image Segmentation Baseline

This repository provides a reproducible baseline for breast ultrasound lesion segmentation on the BUSI dataset. The project implements a complete medical image segmentation pipeline, including dataset preprocessing, image-mask visualization, train/validation/test split, U-Net-based model training, metric evaluation, prediction visualization, Docker environment setup, and GPU server training.

## 1. Project Overview

The goal of this project is to build a complete U-Net series baseline for breast ultrasound image segmentation, rather than training only a single U-Net model.

Current implemented baseline:

* U-Net + ResNet34 encoder
* ImageNet-pretrained ResNet34 encoder loaded from local weight file
* Binary lesion segmentation
* BCE + Dice Loss
* Metrics: Dice, IoU, Precision, Recall
* Dataset: BUSI benign + malignant images

Current test result of the first baseline:

| Model | Encoder  |   Dice |    IoU | Precision | Recall |
| ----- | -------- | -----: | -----: | --------: | -----: |
| U-Net | ResNet34 | 0.7964 | 0.7232 |    0.8270 | 0.8176 |

## 2. Dataset

This project uses the BUSI dataset:

```text
Breast Ultrasound Images Dataset
```

The original dataset contains three classes:

```text
benign
malignant
normal
```

For the first binary lesion segmentation baseline, only the following classes are used:

```text
benign
malignant
```

Expected dataset structure:

```text
data/
└── Dataset_BUSI_with_GT/
    ├── benign/
    │   ├── benign (1).png
    │   ├── benign (1)_mask.png
    │   └── ...
    ├── malignant/
    │   ├── malignant (1).png
    │   ├── malignant (1)_mask.png
    │   └── ...
    └── normal/
        └── ...
```

The dataset is not included in this repository. Please download it manually and place it under:

```text
data/Dataset_BUSI_with_GT/
```

## 3. Repository Structure

```text
.
├── datasets/
│   ├── __init__.py
│   └── busi_dataset.py
├── models/
│   ├── __init__.py
│   └── build_model.py
├── utils/
│   ├── __init__.py
│   ├── losses.py
│   └── metrics.py
├── scripts/
│   ├── create_preview.py
│   ├── split_busi_dataset.py
│   ├── test_dataset.py
│   ├── visualize_dataset.py
│   └── download_encoder_weights.py
├── splits/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── train.py
├── predict.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

## 4. File Description

### `datasets/busi_dataset.py`

PyTorch Dataset class for BUSI segmentation.

Main functions:

* Read image paths and mask paths from CSV files
* Load grayscale ultrasound images
* Convert grayscale images to 3-channel RGB-like input
* Merge multiple masks if one image has more than one mask
* Resize image and mask
* Apply data augmentation
* Return image tensor, mask tensor, image path, and class label

Output format:

```python
{
    "image": image,        # [3, H, W]
    "mask": mask,          # [1, H, W]
    "image_path": path,
    "class": class_name,
}
```

### `models/build_model.py`

Build segmentation models using `segmentation_models_pytorch`.

Supported models:

* `unet`
* `unetpp`
* `fpn`
* `deeplabv3plus`

The first baseline uses:

```text
U-Net + ResNet34 encoder
```

### `utils/losses.py`

Defines loss functions:

* Dice Loss
* BCE + Dice Loss

The current training loss is:

```text
Loss = 0.5 * BCEWithLogitsLoss + 0.5 * DiceLoss
```

### `utils/metrics.py`

Defines binary segmentation metrics:

* Dice
* IoU
* Precision
* Recall

### `scripts/create_preview.py`

Generate image-mask preview figures before training.

Output:

```text
results/preview/
```

### `scripts/split_busi_dataset.py`

Generate train/validation/test CSV files.

Output:

```text
splits/train.csv
splits/val.csv
splits/test.csv
```

### `scripts/test_dataset.py`

Test whether the Dataset and DataLoader work correctly.

### `scripts/visualize_dataset.py`

Visualize image-mask pairs after Dataset transformation and augmentation.

Output:

```text
results/dataset_aug_preview.png
```

### `scripts/download_encoder_weights.py`

Download ResNet34 ImageNet pretrained weights manually.

Recommended weight path:

```text
pretrained/hub/checkpoints/resnet34-b627a593.pth
```

### `train.py`

Main training script.

Main functions:

* Build Dataset and DataLoader
* Build segmentation model
* Load local ResNet34 pretrained encoder weights
* Train model
* Validate model
* Save best and last checkpoints
* Write TensorBoard logs

### `predict.py`

Prediction and visualization script.

Main functions:

* Load trained checkpoint
* Run inference on validation or test set
* Calculate Dice, IoU, Precision, Recall
* Save prediction visualization figures

## 5. Environment Setup

### Option 1: Install with pip

```bash
pip install -r requirements.txt
```

Recommended `requirements.txt`:

```txt
segmentation-models-pytorch==0.3.3
albumentations==1.4.18
opencv-python-headless==4.10.0.84
matplotlib==3.8.4
scikit-learn==1.5.2
pandas==2.2.3
numpy==1.26.4
tqdm==4.66.5
tensorboard==2.17.1
```

### Option 2: Docker

Build the Docker image:

```bash
docker build -t busi-unet:latest .
```

Run with CPU:

```bash
docker run -it --rm \
  -v "$(pwd)":/workspace \
  -w /workspace \
  busi-unet:latest
```

Run with GPU:

```bash
docker run --gpus all -it --rm \
  -v "$(pwd)":/workspace \
  -w /workspace \
  busi-unet:latest
```

## 6. Data Preparation

### 6.1 Generate Preview Images

```bash
python scripts/create_preview.py
```

Optional:

```bash
python scripts/create_preview.py --classes benign malignant --max-samples 30
```

Check output:

```text
results/preview/
```

### 6.2 Split Dataset

```bash
python scripts/split_busi_dataset.py
```

This generates:

```text
splits/train.csv
splits/val.csv
splits/test.csv
```

### 6.3 Test Dataset

```bash
python scripts/test_dataset.py
```

Expected output:

```text
Dataset 测试通过！
```

### 6.4 Visualize Augmented Dataset

```bash
python scripts/visualize_dataset.py
```

Check:

```text
results/dataset_aug_preview.png
```

## 7. Pretrained Encoder Weights

To avoid automatic download failure during model construction, download ResNet34 weights manually.

Expected path:

```text
pretrained/hub/checkpoints/resnet34-b627a593.pth
```

During training, use:

```bash
--encoder-weights none
--local-encoder-weight-path pretrained/hub/checkpoints/resnet34-b627a593.pth
```

## 8. Training

### 8.1 Debug Training

```bash
python train.py \
  --model-name unet \
  --encoder-name resnet34 \
  --encoder-weights none \
  --local-encoder-weight-path pretrained/hub/checkpoints/resnet34-b627a593.pth \
  --image-size 256 \
  --batch-size 2 \
  --epochs 3 \
  --lr 1e-4 \
  --num-workers 0 \
  --use-amp
```

### 8.2 Formal Training

```bash
python train.py \
  --model-name unet \
  --encoder-name resnet34 \
  --encoder-weights none \
  --local-encoder-weight-path pretrained/hub/checkpoints/resnet34-b627a593.pth \
  --image-size 256 \
  --batch-size 8 \
  --epochs 50 \
  --lr 1e-4 \
  --num-workers 4 \
  --use-amp
```

Checkpoints are saved to:

```text
checkpoints/unet_resnet34_256/
├── best.pth
└── last.pth
```

TensorBoard logs are saved to:

```text
results/logs/
```

## 9. TensorBoard

Start TensorBoard:

```bash
tensorboard --logdir results/logs
```

Open in browser:

```text
http://localhost:6006
```

Main curves:

* Loss/train
* Loss/val
* Dice/train
* Dice/val
* IoU/train
* IoU/val

Expected trend:

```text
Loss decreases.
Dice and IoU increase.
Train and validation curves should not diverge too much.
```

## 10. Prediction and Evaluation

Run prediction on the test set:

```bash
python predict.py \
  --csv-path splits/test.csv \
  --ckpt-path checkpoints/unet_resnet34_256/best.pth \
  --model-name unet \
  --encoder-name resnet34 \
  --image-size 256 \
  --batch-size 8 \
  --threshold 0.5 \
  --max-samples 50 \
  --save-dir results/predictions/test_unet_resnet34_256
```

Prediction figures are saved to:

```text
results/predictions/test_unet_resnet34_256/
```

Each prediction figure contains:

```text
Image | GT Mask | Pred Prob | Pred Mask | Overlay
```

In the overlay:

```text
Green = Ground Truth
Red   = Prediction
```

## 11. Metrics Explanation

| Metric    | Meaning                                              |
| --------- | ---------------------------------------------------- |
| Dice      | Overlap between predicted mask and ground truth mask |
| IoU       | Intersection over Union, stricter than Dice          |
| Precision | How many predicted lesion pixels are truly lesion    |
| Recall    | How many true lesion pixels are detected             |

Precision and Recall interpretation:

```text
High Precision: fewer false positive pixels, less over-segmentation.
High Recall: fewer false negative pixels, less under-segmentation.
```

## 12. Current Result

First baseline:

```text
Model: U-Net
Encoder: ResNet34
Image size: 256
Loss: BCE + Dice
Optimizer: AdamW
Epochs: 100
```

Validation result:

```text
Best Val Dice: 0.8665
```

Test result:

```text
Dice     : 0.7964
IoU      : 0.7232
Precision: 0.8270
Recall   : 0.8176
```

This result shows that U-Net + ResNet34 can reasonably segment breast ultrasound lesion regions on the BUSI dataset. Precision and Recall are close, indicating that the model has no obvious severe bias toward over-segmentation or under-segmentation.

## 13. Future Work

Planned baselines:

| Model      | Encoder  |
| ---------- | -------- |
| U-Net      | ResNet34 |
| U-Net++    | ResNet34 |
| FPN        | ResNet34 |
| DeepLabV3+ | ResNet34 |

Example command for U-Net++:

```bash
python train.py \
  --model-name unetpp \
  --encoder-name resnet34 \
  --encoder-weights none \
  --local-encoder-weight-path pretrained/hub/checkpoints/resnet34-b627a593.pth \
  --image-size 256 \
  --batch-size 8 \
  --epochs 100 \
  --lr 1e-4 \
  --num-workers 4 \
  --use-amp
```

## 14. Notes

Large files are not included in this repository:

```text
data/
pretrained/
checkpoints/
results/
```

Please download the BUSI dataset and ResNet34 pretrained weights manually before training.
