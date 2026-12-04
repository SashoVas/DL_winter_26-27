from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torch.utils import data
from torchvision.io import ImageReadMode, read_image
from torchvision.transforms import v2


def load_fashion_mnist_loaders(
    batch_size: int,
) -> tuple[data.DataLoader, data.DataLoader, list[str]]:
    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize([64, 64], antialias=True),
        ]
    )
    dataset_train = torchvision.datasets.FashionMNIST(
        root="DATA/fashion_mnist", train=True, download=True, transform=transform
    )
    dataset_test = torchvision.datasets.FashionMNIST(
        root="DATA/fashion_mnist", train=False, download=True, transform=transform
    )
    dataloader_train = data.DataLoader(
        dataset_train,
        shuffle=True,
        batch_size=batch_size,
    )
    dataloader_test = data.DataLoader(
        dataset_test,
        shuffle=True,
        batch_size=batch_size,
    )

    return dataloader_train, dataloader_test, dataset_train.classes


def load_cifar10_loaders(
    batch_size: int,
) -> tuple[data.DataLoader, data.DataLoader, data.DataLoader, list[str]]:
    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize([64, 64], antialias=True),
        ]
    )
    torchvision.datasets.CIFAR10.url = (
        "https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/"
        "resolve/c6e562aecc3a2dd5ee13f9d91630d81219c6a126/"
        "cifar-10-python.tar.gz"
    )
    dataset_train = torchvision.datasets.CIFAR10(
        root="DATA/cifar10", train=True, download=True, transform=transform
    )
    dataset_test = torchvision.datasets.CIFAR10(
        root="DATA/cifar10", train=False, download=True, transform=transform
    )
    dataset_val, dataset_test = data.random_split(
        dataset_test,
        [0.5, 0.5],
    )
    dataloader_train = data.DataLoader(
        dataset_train,
        shuffle=True,
        batch_size=batch_size,
    )
    dataloader_test = data.DataLoader(
        dataset_test,
        shuffle=False,
        batch_size=batch_size,
    )
    dataloader_val = data.DataLoader(
        dataset_val,
        shuffle=False,
        batch_size=batch_size,
    )

    return dataloader_train, dataloader_val, dataloader_test, dataset_train.classes


def load_clouds_loaders(
    batch_size: int,
) -> tuple[data.DataLoader, data.DataLoader, data.DataLoader, list[str]]:
    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize([64, 64], antialias=True),
        ]
    )
    dataset_train = torchvision.datasets.ImageFolder(
        root="DATA/clouds/clouds_train", transform=transform
    )
    dataset_test = torchvision.datasets.ImageFolder(
        root="DATA/clouds/clouds_test", transform=transform
    )
    dataset_val, dataset_test = data.random_split(
        dataset_test,
        [0.5, 0.5],
    )
    dataloader_train = data.DataLoader(
        dataset_train,
        shuffle=True,
        batch_size=batch_size,
    )
    dataloader_test = data.DataLoader(
        dataset_test,
        shuffle=False,
        batch_size=batch_size,
    )
    dataloader_val = data.DataLoader(
        dataset_val,
        shuffle=False,
        batch_size=batch_size,
    )

    return dataloader_train, dataloader_val, dataloader_test, dataset_train.classes


def compute_receptive_field(layers: list):
    rec_field = 1
    jumps = 1
    for kernel_size, stride in layers:
        rec_field += (kernel_size - 1) * jumps
        jumps *= stride
    return rec_field


def load_oxford_pet_segmentation(
    split: str, num_images: int = -1, offset: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    root = Path("DATA/oxford_pet_segmentation") / split
    image_paths = sorted((root / "images").glob("*.png"))[offset:]
    if num_images != -1:
        image_paths = image_paths[:num_images]

    images = (
        torch.stack([read_image(str(p), ImageReadMode.RGB) for p in image_paths]).to(
            torch.float32
        )
        / 255
    )
    trimaps = (
        torch.stack(
            [
                read_image(str(root / "trimaps" / p.name), ImageReadMode.GRAY)
                for p in image_paths
            ]
        )
        .squeeze(1)
        .to(torch.int64)
    )
    return images, trimaps


OVERLAY_CLASS_COLORS = torch.tensor(
    [
        [0.9, 0.2, 0.2],  # class 0 - red
        [0.2, 0.9, 0.2],  # class 1 - green
        [0.2, 0.2, 0.9],  # class 2 - blue
    ]
)


def make_overlay(
    image: torch.Tensor, mask: torch.Tensor, alpha: float = 0.5
) -> torch.Tensor:
    color_map = OVERLAY_CLASS_COLORS[mask].movedim(-1, -3)
    return (1 - alpha) * image + alpha * color_map


def upsample_nearest_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    scale_factor: int = 2,
) -> torch.Tensor:
    upsampled = torch.nn.functional.interpolate(
        x, scale_factor=scale_factor, mode="nearest"
    )

    kernel_size = weight.shape[-1]
    return torch.nn.functional.conv2d(upsampled, weight, bias, padding=kernel_size // 2)


def upsample_bilinear_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    scale_factor: int = 2,
) -> torch.Tensor:
    upsampled = torch.nn.functional.interpolate(
        x, scale_factor=scale_factor, mode="bilinear"
    )

    kernel_size = weight.shape[-1]
    return torch.nn.functional.conv2d(upsampled, weight, bias, padding=kernel_size // 2)


def compute_transposed_conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int = 1,
    padding: int = 0,
    output_padding: int = 0,
) -> torch.Tensor:
    unbatched = x.dim() == 3
    if unbatched:
        x = x.unsqueeze(0)

    n, _, h, w = x.shape
    _, out_channels, k_h, k_w = weight.shape

    full_h = (h - 1) * stride + k_h + output_padding
    full_w = (w - 1) * stride + k_w + output_padding
    full = torch.zeros(n, out_channels, full_h, full_w)

    for top in range(0, (h - 1) * stride + 1, stride):
        for left in range(0, (w - 1) * stride + 1, stride):
            pixel = x[:, :, top // stride, left // stride]
            stamp = torch.einsum("nc,cokl->nokl", pixel, weight)
            full[:, :, top : top + k_h, left : left + k_w] += stamp

    out_h = (h - 1) * stride - 2 * padding + k_h + output_padding
    out_w = (w - 1) * stride - 2 * padding + k_w + output_padding
    out = full[:, :, padding : padding + out_h, padding : padding + out_w]

    if bias is not None:
        out = out + bias.view(1, -1, 1, 1)

    return out.squeeze(0) if unbatched else out


def pixel_shuffle_upsample(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    upscale_factor: int = 2,
) -> torch.Tensor:
    kernel_size = weight.shape[-1]
    y = torch.nn.functional.conv2d(x, weight, bias, padding=kernel_size // 2)

    return torch.nn.functional.pixel_shuffle(y, upscale_factor)


def compute_boundary_weight_map(
    mask: torch.Tensor, w0: float = 10.0, sigma: float = 5.0
) -> torch.Tensor:
    x = mask.reshape(-1, 1, *mask.shape[-2:]).float()
    # my idea is to use pooling with x and -x to find 3x3 patches, that have more than 1 different values
    boundary = F.max_pool2d(x, kernel_size=3, padding=1, stride=1) != -F.max_pool2d(
        -x, kernel_size=3, padding=1, stride=1
    )

    dist = torch.zeros_like(x)
    dist[boundary] = 1
    # To detect pixels at distance n, we use max pooling with 3x3 kernel size to detect pixels with neighbors with distance n-1 that have no distance yet
    for step in range(max(x.shape[-1], x.shape[-2])):
        neighboring = F.max_pool2d(dist, kernel_size=3, padding=1, stride=1) == step + 1
        dist[neighboring & (dist == 0)] = step + 2
    dist[dist == 0] = float("inf")
    dist = dist - 1
    dist = dist.reshape(mask.shape)
    counts = torch.bincount(mask.flatten()).float()
    class_weights = counts.sum() / ((counts > 0).sum() * counts)
    instance_class_weights = class_weights[mask]
    return instance_class_weights + w0 * torch.exp(-(dist**2) / (2 * sigma**2))


def weighted_cross_entropy_2d(logits, target, weight_map):
    per_pixel = F.cross_entropy(logits, target, reduction="none")
    return (per_pixel * weight_map).sum() / weight_map.sum()


def compute_unet_paper_boundary_weight_map(
    instance_mask: torch.Tensor, w0: float = 10.0, sigma: float = 5.0
) -> torch.Tensor:
    foreground = (instance_mask > 0).long()
    class_freq = (
        torch.bincount(foreground.flatten(), minlength=2).float() / foreground.numel()
    )
    w_c = 1.0 / class_freq[foreground].clamp(min=1e-6)

    ids = instance_mask.unique()
    ids = ids[ids > 0]
    if len(ids) < 2:
        return w_c

    x = instance_mask.reshape(-1, 1, *instance_mask.shape[-2:]).float()
    dists = []
    for i in ids:
        dist = torch.zeros_like(x)
        dist[x == i] = 1
        for step in range(max(x.shape[-1], x.shape[-2])):
            neighboring = (
                F.max_pool2d(dist, kernel_size=3, padding=1, stride=1) == step + 1
            )
            dist[neighboring & (dist == 0)] = step + 2
        dist[dist == 0] = float("inf")
        dist = dist - 1
        dists.append(dist.reshape(instance_mask.shape))

    d1, d2 = torch.stack(dists).topk(2, dim=0, largest=False).values
    border = w0 * torch.exp(-((d1 + d2) ** 2) / (2 * sigma**2))
    return w_c + border * (instance_mask == 0)
