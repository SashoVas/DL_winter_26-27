import numpy as np
import torch
import torchvision.transforms
from PIL import Image


def load_image(path: str, max_size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    scale = max_size / max(image.size)
    new_size = (round(image.width * scale), round(image.height * scale))
    image = image.resize(new_size, Image.Resampling.BICUBIC)
    return torchvision.transforms.functional.to_tensor(image)


def _build_imagenet_stats(
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    return mean, std


def normalize_for_vgg(image: torch.Tensor) -> torch.Tensor:
    mean, std = _build_imagenet_stats(image.device)
    return (image - mean) / std


def denormalize_for_display(image: torch.Tensor) -> torch.Tensor:
    mean, std = _build_imagenet_stats(image.device)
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
