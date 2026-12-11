import torch
import torchvision

from dl_lib.nn.module import Module
from dl_lib.style_transfer.image import normalize_for_vgg


class VggFeatureExtractor(Module):
    @staticmethod
    def _name_layers(backbone: torch.nn.Sequential) -> dict[int, str]:
        names = {}
        block = 1
        conv = 0
        for index, layer in enumerate(backbone):
            if isinstance(layer, torch.nn.Conv2d):
                conv += 1
                names[index] = f"conv{block}_{conv}"
            elif isinstance(layer, (torch.nn.MaxPool2d, torch.nn.AvgPool2d)):
                block += 1
                conv = 0
                names[index] = "pooling"
            else:
                names[index] = "not layer"
        return names

    def __init__(
        self,
        layers: tuple[str, ...],
        weights: (
            torchvision.models.VGG19_Weights | None
        ) = torchvision.models.VGG19_Weights.IMAGENET1K_V1,
    ):
        super().__init__()
        self.layers = layers
        self.backbone = torchvision.models.vgg19(weights=weights).features.eval()
        for index, layer in enumerate(self.backbone):
            if isinstance(layer, torch.nn.MaxPool2d):
                self.backbone[index] = torch.nn.AvgPool2d(kernel_size=2, stride=2)
            elif isinstance(layer, torch.nn.ReLU):
                layer.inplace = False
        self.backbone.requires_grad_(False)
        self.layer_names = self._name_layers(self.backbone)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        x = normalize_for_vgg(images)
        features = {}
        for index, layer in enumerate(self.backbone):
            x = layer(x)
            if self.layer_names[index] in self.layers:
                features[self.layer_names[index]] = x
        return features

    def to(self, device: torch.device | str) -> "VggFeatureExtractor":
        self.backbone.to(device)
        return self
