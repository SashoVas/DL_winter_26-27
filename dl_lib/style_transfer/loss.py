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
    return calculate_style_grams(activations, layers)


class StyleTransferObjective:
    def __init__(self, content_layer_weights, style_layer_weights, content_weight, style_weight):
        if not style_layer_weights:
            raise ValueError("style_layer_weights must not be empty")

        weights = [
            *style_layer_weights.values(), content_weight, style_weight, *content_layer_weights.values()]
        if any(weight < 0 for weight in weights):
            raise ValueError("weights must be non-negative")

        self.content_layer_weights = content_layer_weights
        self.style_layer_weights = style_layer_weights
        self.content_weight = content_weight
        self.style_weight = style_weight

    def style_layers(self):
        return list(self.style_layer_weights)

    def content_layers(self):
        return list(self.content_layer_weights)

    def combine(self, content_loss, style_loss):
        return self.content_weight * content_loss + self.style_weight * style_loss


class StyleTargets:
    def __init__(self, content_activations, style_grams):
        self.content_activations = content_activations
        self.style_grams = style_grams

    @staticmethod
    def build(extractor, content_image, style_image, objective):
        content_features = extract_image_features(extractor, content_image)
        style_features = extract_image_features(extractor, style_image)
        style_grams = build_style_grams(
            style_features, objective.style_layers())
        return StyleTargets(
            {layer: content_features[layer].detach()
                for layer in objective.content_layers()},
            {layer: gram.detach() for layer, gram in style_grams.items()},
        )


class StyleTransferLoss:
    def __init__(self, extractor, targets, objective):
        self.extractor = extractor
        self.targets = targets
        self.objective = objective

    def score(self, image):
        features = extract_image_features(self.extractor, image)
        content_loss = calculate_content_loss(
            features, self.targets.content_activations, self.objective.content_layer_weights
        )
        grams = build_style_grams(features, self.objective.style_layers())
        style_loss = calculate_style_loss(
            grams, self.targets.style_grams, self.objective.style_layer_weights
        )
        return content_loss, style_loss

    def __call__(self, image):
        content_loss, style_loss = self.score(image)
        return self.objective.combine(content_loss, style_loss)


def make_style_transfer_loss(extractor, content_image, style_image, objective):
    targets = StyleTargets.build(
        extractor, content_image, style_image, objective)
    return StyleTransferLoss(extractor, targets, objective)
