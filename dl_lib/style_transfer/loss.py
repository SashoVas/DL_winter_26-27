import torch

from dl_lib.style_transfer.functional import calculate_style_grams


def build_style_grams(
    activations: dict[str, torch.Tensor],
    layers: list[str],
) -> dict[str, torch.Tensor]:
    return calculate_style_grams(activations, layers)
