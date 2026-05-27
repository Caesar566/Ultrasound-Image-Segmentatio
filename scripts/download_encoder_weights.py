from pathlib import Path
import sys
import urllib.request
from urllib.error import URLError, HTTPError

import torch
from tqdm import tqdm
import segmentation_models_pytorch as smp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


# PyTorch torchvision ResNet34 ImageNet 预训练权重
RESNET34_URL = "https://download.pytorch.org/models/resnet34-b627a593.pth"
RESNET34_FILENAME = "resnet34-b627a593.pth"


class DownloadProgressBar(tqdm):
    def update_to(self, block_num=1, block_size=1, total_size=None):
        """
        block_num: 已下载的数据块数量
        block_size: 每个数据块大小
        total_size: 文件总大小
        """
        if total_size is not None:
            self.total = total_size

        downloaded = block_num * block_size
        self.update(downloaded - self.n)


def get_torch_cache_dir() -> Path:
    """
    返回 PyTorch hub checkpoints 缓存目录。
    默认一般是 ~/.cache/torch/hub/checkpoints
    如果设置了 TORCH_HOME，则会使用 TORCH_HOME/hub/checkpoints
    """
    cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def download_with_progress(url: str, save_path: Path):
    print("=" * 80, flush=True)
    print("准备下载 ResNet34 ImageNet 预训练权重", flush=True)
    print(f"下载地址: {url}", flush=True)
    print(f"保存路径: {save_path}", flush=True)
    print("=" * 80, flush=True)

    if save_path.exists():
        size_mb = save_path.stat().st_size / 1024 / 1024
        print(f"文件已存在，跳过下载: {save_path}", flush=True)
        print(f"文件大小: {size_mb:.2f} MB", flush=True)
        return

    try:
        with DownloadProgressBar(
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            miniters=1,
            desc=save_path.name,
        ) as progress_bar:
            urllib.request.urlretrieve(
                url,
                filename=save_path,
                reporthook=progress_bar.update_to,
            )

        size_mb = save_path.stat().st_size / 1024 / 1024
        print("\n下载完成", flush=True)
        print(f"文件大小: {size_mb:.2f} MB", flush=True)

    except HTTPError as e:
        print(f"[HTTP 错误] 下载失败: {e}", flush=True)
        raise

    except URLError as e:
        print(f"[网络错误] 下载失败: {e}", flush=True)
        raise

    except KeyboardInterrupt:
        print("\n用户中断下载，正在删除不完整文件...", flush=True)
        if save_path.exists():
            save_path.unlink()
        raise


def verify_with_smp():
    """
    验证 segmentation_models_pytorch 能否正常从缓存加载 resnet34 imagenet 权重。
    """
    print("=" * 80, flush=True)
    print("开始验证 segmentation_models_pytorch 是否能读取本地缓存权重...", flush=True)

    encoder = smp.encoders.get_encoder(
        name="resnet34",
        in_channels=3,
        depth=5,
        weights="imagenet",
    )

    print("验证成功：ResNet34 encoder 已成功加载 ImageNet 权重", flush=True)
    print(f"Encoder 类型: {type(encoder)}", flush=True)
    print("=" * 80, flush=True)


def main():
    cache_dir = get_torch_cache_dir()
    save_path = cache_dir / RESNET34_FILENAME

    print(f"PyTorch hub 目录: {torch.hub.get_dir()}", flush=True)
    print(f"checkpoints 目录: {cache_dir}", flush=True)

    download_with_progress(
        url=RESNET34_URL,
        save_path=save_path,
    )

    #verify_with_smp()

    print("当前缓存目录中的 ResNet34 权重文件:", flush=True)
    for p in cache_dir.glob("*resnet34*.pth"):
        print(f" - {p}", flush=True)

    print("\n完成。之后训练时使用 --encoder-weights imagenet 会优先读取本地缓存。", flush=True)


if __name__ == "__main__":
    main()