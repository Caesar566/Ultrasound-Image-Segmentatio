from pathlib import Path
import torch
import segmentation_models_pytorch as smp


def load_resnet34_imagenet_to_encoder(model, weight_path: str):
    """
    手动加载 torchvision ResNet34 ImageNet 权重到 SMP 的 encoder 中。

    兼容两种情况：
    1. load_state_dict 返回 IncompatibleKeys
    2. load_state_dict 返回 None
    """
    weight_path = Path(weight_path).expanduser()

    if not weight_path.exists():
        raise FileNotFoundError(f"找不到 ResNet34 权重文件: {weight_path}")

    print("=" * 80, flush=True)
    print("正在手动加载 ResNet34 ImageNet 权重到 encoder", flush=True)
    print(f"权重路径: {weight_path}", flush=True)

    state_dict = torch.load(weight_path, map_location="cpu")

    result = model.encoder.load_state_dict(
        state_dict,
        strict=False,
    )

    print("ResNet34 权重加载完成", flush=True)

    if result is None:
        print("load_state_dict 返回 None：当前环境未提供 missing/unexpected keys 信息", flush=True)
    else:
        missing_keys = getattr(result, "missing_keys", [])
        unexpected_keys = getattr(result, "unexpected_keys", [])

        print(f"missing_keys 数量: {len(missing_keys)}", flush=True)
        print(f"unexpected_keys 数量: {len(unexpected_keys)}", flush=True)

        if len(missing_keys) > 0:
            print("部分 missing_keys 示例:", flush=True)
            for k in missing_keys[:10]:
                print("  ", k, flush=True)

        if len(unexpected_keys) > 0:
            print("部分 unexpected_keys 示例:", flush=True)
            for k in unexpected_keys[:10]:
                print("  ", k, flush=True)

    print("=" * 80, flush=True)

    return model


def build_model(
    model_name: str = "unet",
    encoder_name: str = "resnet34",
    encoder_weights: str | None = None,
    in_channels: int = 3,
    classes: int = 1,
    local_encoder_weight_path: str | None = None,
):
    """
    构建分割模型。

    注意：
    如果 local_encoder_weight_path 不为空，则不会让 SMP 自动下载 imagenet 权重，
    而是先 encoder_weights=None 构建模型，再手动加载本地 ResNet34 权重。
    """

    model_name = model_name.lower()

    # 如果指定了本地权重，就不要让 smp 自动下载
    smp_encoder_weights = None if local_encoder_weight_path else encoder_weights

    if model_name == "unet":
        model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=smp_encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=None,
        )

    elif model_name in ["unetplusplus", "unet++", "unetpp"]:
        model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=smp_encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=None,
        )

    elif model_name == "fpn":
        model = smp.FPN(
            encoder_name=encoder_name,
            encoder_weights=smp_encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=None,
        )

    elif model_name in ["deeplabv3plus", "deeplabv3+"]:
        model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=smp_encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=None,
        )

    else:
        raise ValueError(f"不支持的模型名称: {model_name}")

    if local_encoder_weight_path is not None:
        if encoder_name != "resnet34":
            raise ValueError("当前手动加载逻辑只适用于 resnet34")

        model = load_resnet34_imagenet_to_encoder(
            model=model,
            weight_path=local_encoder_weight_path,
        )

    return model