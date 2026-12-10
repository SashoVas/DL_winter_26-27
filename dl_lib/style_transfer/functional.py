import torch
from dl_lib.style_transfer.feature_extractor import VggFeatureExtractor


def calculate_content_loss(
    activations: torch.Tensor,
    target: torch.Tensor,
):
    return torch.nn.functional.mse_loss(activations, target)


def extract_image_features(extractor: VggFeatureExtractor, image: torch.Tensor):
    return extractor(image.unsqueeze(0))
