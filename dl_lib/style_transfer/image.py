import numpy as np
import torch
import torchvision.transforms
from PIL import Image


def load_image(path: str, size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    scale = size / max(image.size)
    new_size = (
        max(1, round(image.width * scale)),
        max(1, round(image.height * scale)),
    )
    image = image.resize(new_size, Image.Resampling.BICUBIC)
    return torchvision.transforms.functional.to_tensor(image)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _build_imagenet_stats(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(IMAGENET_MEAN, device=image.device, dtype=image.dtype)
    std = torch.tensor(IMAGENET_STD, device=image.device, dtype=image.dtype)
    return mean.view(3, 1, 1), std.view(3, 1, 1)


def normalize_for_vgg(image: torch.Tensor) -> torch.Tensor:
    mean, std = _build_imagenet_stats(image)
    return (image - mean) / std


def denormalize_for_display(image: torch.Tensor) -> torch.Tensor:
    mean, std = _build_imagenet_stats(image)
    return (image * std + mean).clamp(0, 1)


def convert_to_hwc_numpy(image: torch.Tensor) -> np.ndarray:
    return image.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def resize_to_match(image: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    resized = torch.nn.functional.interpolate(
        image.unsqueeze(0),
        size=reference.shape[-2:],
        mode="bicubic",
        align_corners=False,
    )
    return resized[0].clamp(0, 1)
