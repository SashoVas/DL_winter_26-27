from collections.abc import Callable

import torch


def calculate_content_loss(
    activations: torch.Tensor | dict[str, torch.Tensor],
    target: torch.Tensor | dict[str, torch.Tensor],
    weights: dict[str, float] | None = None,
) -> torch.Tensor:
    # Here i made an option to accept multiple layers for the loss.
    if isinstance(activations, dict):
        assert isinstance(target, dict) and weights is not None
        return torch.stack(
            [
                weight * calculate_content_loss(activations[layer], target[layer])
                for layer, weight in weights.items()
            ]
        ).sum()
    assert isinstance(target, torch.Tensor)
    return _calculate_mean_squared_error(activations, target)


def extract_image_features(
    extractor: Callable[[torch.Tensor], dict[str, torch.Tensor]],
    image: torch.Tensor,
) -> dict[str, torch.Tensor]:
    return extractor(image.unsqueeze(0))


def calculate_gram_matrix(activations: torch.Tensor) -> torch.Tensor:
    batch_size, channels, height, width = activations.shape
    features = activations.reshape(batch_size, channels, height * width)
    return features @ features.transpose(1, 2) / (channels * height * width)


def _calculate_mean_squared_error(
    generated: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    return ((generated - target) ** 2).mean()


def calculate_style_grams(
    activations: dict[str, torch.Tensor],
    layers: list[str],
) -> dict[str, torch.Tensor]:
    return {layer: calculate_gram_matrix(activations[layer]) for layer in layers}


def calculate_style_loss_terms(
    generated_activations: dict[str, torch.Tensor],
    target_grams: dict[str, torch.Tensor],
    layer_weights: dict[str, float],
) -> dict[str, torch.Tensor]:
    return {
        layer: weight
        * _calculate_mean_squared_error(
            calculate_gram_matrix(generated_activations[layer]), target_grams[layer]
        )
        for layer, weight in layer_weights.items()
    }


def calculate_style_loss(
    generated_activations: dict[str, torch.Tensor],
    target_grams: dict[str, torch.Tensor],
    layer_weights: dict[str, float],
) -> torch.Tensor:
    terms = calculate_style_loss_terms(
        generated_activations, target_grams, layer_weights
    )
    return torch.stack(list(terms.values())).sum()
