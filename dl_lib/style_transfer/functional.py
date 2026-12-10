import torch
from dl_lib.style_transfer.feature_extractor import VggFeatureExtractor


def calculate_content_loss(
    activations: torch.Tensor,
    target: torch.Tensor,
):
    return torch.nn.functional.mse_loss(activations, target)


def extract_image_features(extractor: VggFeatureExtractor, image: torch.Tensor):
    return extractor(image.unsqueeze(0))


def calculate_gram_matrix(activations: torch.Tensor):
    activations = activations.reshape(activations.shape[0], activations.shape[1], -1)
    return activations @ activations.transpose(1, 2)
