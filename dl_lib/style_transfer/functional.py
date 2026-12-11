import torch

from dl_lib.style_transfer.feature_extractor import VggFeatureExtractor


def calculate_content_loss(
    activations: dict[str, torch.Tensor],
    target: dict[str, torch.Tensor],
    weights: dict[str, float],
) -> float:
    return torch.stack([weights[layer] * torch.nn.functional.mse_loss(activations[layer], target[layer]) for layer in weights]).sum()


def extract_image_features(extractor: VggFeatureExtractor, image: torch.Tensor) -> dict:
    return extractor(image.unsqueeze(0))


def calculate_gram_matrix(activations: torch.Tensor) -> torch.Tensor:
    activations = activations.reshape(
        activations.shape[0], activations.shape[1], -1)
    return (
        activations
        @ activations.transpose(1, 2)
        / (activations.shape[-3] * activations.shape[-2] * activations.shape[-1])
    )


def calculate_style_grams(
    activations: dict[str, torch.Tensor],
    layers: list[str],
) -> dict[str, torch.Tensor]:
    return {layer: calculate_gram_matrix(activations[layer]) for layer in layers}


def calculate_style_loss_terms(
    generated_grams: dict[str, torch.Tensor],
    target_grams: dict[str, torch.Tensor],
    layer_weights: dict[str, float],
) -> dict[str, torch.Tensor]:
    return {
        layer: weight
        * torch.nn.functional.mse_loss(generated_grams[layer], target_grams[layer])
        for layer, weight in layer_weights.items()
    }


def calculate_style_loss(
    generated_grams: dict[str, torch.Tensor],
    target_grams: dict[str, torch.Tensor],
    layer_weights: dict[str, float],
) -> torch.Tensor:
    terms = calculate_style_loss_terms(
        generated_grams, target_grams, layer_weights)
    return torch.stack(list(terms.values())).sum()
