from typing import Any

import torch

from dl_lib.style_transfer.functional import (
    calculate_content_loss,
    calculate_style_grams,
    calculate_style_loss,
    extract_image_features,
)


def build_style_grams(
    activations: dict[str, torch.Tensor],
    layers: list[str],
) -> dict[str, torch.Tensor]:
    grams = calculate_style_grams(activations, layers)
    return {layer: gram.detach() for layer, gram in grams.items()}


class StyleTransferObjective:
    def __init__(
        self,
        content_layer: str | dict[str, float],
        style_layer_weights: dict[str, float],
        content_weight: float,
        style_weight: float,
    ):
        # I made the class able to accept content_layer as a dict of layers, so that the loss can have multiple content layers in the loss.
        if not style_layer_weights:
            raise ValueError("style_layer_weights must name at least one layer")
        if isinstance(content_layer, dict) and not content_layer:
            raise ValueError("content_layer must name at least one layer")

        named_weights = {"content_weight": content_weight, "style_weight": style_weight}
        named_weights |= {
            f"style_layer_weights[{layer!r}]": weight
            for layer, weight in style_layer_weights.items()
        }
        if isinstance(content_layer, dict):
            named_weights |= {
                f"content_layer[{layer!r}]": weight
                for layer, weight in content_layer.items()
            }
        for name, weight in named_weights.items():
            if weight < 0:
                raise ValueError(f"weights must be non-negative, got: {name}")

        self.content_layer = content_layer
        self.style_layer_weights = style_layer_weights
        self.content_weight = content_weight
        self.style_weight = style_weight

    @property
    def content_layers(self) -> tuple[str, ...]:
        if isinstance(self.content_layer, dict):
            return tuple(self.content_layer)
        return (self.content_layer,)

    @property
    def style_layers(self) -> tuple[str, ...]:
        return tuple(self.style_layer_weights)

    def combine(
        self, content_loss: torch.Tensor, style_loss: torch.Tensor
    ) -> torch.Tensor:
        return self.content_weight * content_loss + self.style_weight * style_loss


class StyleTargets:
    def __init__(
        self,
        content_activation: Any,
        style_grams: dict[str, torch.Tensor],
    ):
        # A tensor for one content layer, a dict of tensors for several.
        self.content_activation: Any = content_activation
        self.style_grams = style_grams

    @staticmethod
    def build(
        extractor,
        content_image: torch.Tensor,
        style_image: torch.Tensor,
        objective: StyleTransferObjective,
    ) -> "StyleTargets":
        content_features = extract_image_features(extractor, content_image)
        style_features = extract_image_features(extractor, style_image)
        if isinstance(objective.content_layer, dict):
            content_activation = {
                layer: content_features[layer].detach()
                for layer in objective.content_layer
            }
        else:
            content_activation = content_features[objective.content_layer].detach()
        return StyleTargets(
            content_activation,
            build_style_grams(style_features, list(objective.style_layers)),
        )


class StyleTransferLoss:
    def __init__(
        self, extractor, targets: StyleTargets, objective: StyleTransferObjective
    ):
        self.extractor = extractor
        self.targets = targets
        self.objective = objective

    def score(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = extract_image_features(self.extractor, image)
        content_layer = self.objective.content_layer
        if isinstance(content_layer, dict):
            content_loss = calculate_content_loss(
                features, self.targets.content_activation, content_layer
            )
        else:
            content_loss = calculate_content_loss(
                features[content_layer], self.targets.content_activation
            )
        style_loss = calculate_style_loss(
            features, self.targets.style_grams, self.objective.style_layer_weights
        )
        return content_loss, style_loss

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return self.objective.combine(*self.score(image))


def make_style_transfer_loss(
    extractor,
    content_image: torch.Tensor,
    style_image: torch.Tensor,
    objective: StyleTransferObjective,
) -> StyleTransferLoss:
    targets = StyleTargets.build(extractor, content_image, style_image, objective)
    return StyleTransferLoss(extractor, targets, objective)
