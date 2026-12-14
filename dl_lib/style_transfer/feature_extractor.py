from typing import cast

import torch
import torchvision

from dl_lib.nn.module import Module
from dl_lib.style_transfer.image import normalize_for_vgg


class VggFeatureExtractor(Module):
    def __init__(
        self,
        layers: tuple[str, ...],
        weights: (
            torchvision.models.VGG19_Weights | None
        ) = torchvision.models.VGG19_Weights.IMAGENET1K_V1,
    ):
        super().__init__()
        self.features = cast(
            torch.nn.Sequential, torchvision.models.vgg19(weights=weights).features
        ).eval()
        for index, layer in enumerate(self.features):
            if isinstance(layer, torch.nn.MaxPool2d):
                self.features[index] = torch.nn.AvgPool2d(kernel_size=2, stride=2)
            elif isinstance(layer, torch.nn.ReLU):
                layer.inplace = False
        self.features.requires_grad_(False)
        self.layer_names = self._name_layers(self.features)

        unknown = [name for name in layers if name not in self.layer_names.values()]
        if unknown:
            raise ValueError(f"Unknown layer names: {unknown}")
        self.layers = tuple(layers)

    @staticmethod
    def _name_layers(backbone: torch.nn.Sequential) -> dict[int, str]:
        names, block, conv = {}, 1, 0
        for index, layer in enumerate(backbone):
            if isinstance(layer, torch.nn.Conv2d):
                conv += 1
                names[index] = f"conv{block}_{conv}"
            elif isinstance(layer, (torch.nn.MaxPool2d, torch.nn.AvgPool2d)):
                block, conv = block + 1, 0
        return names

    def __call__(self, x: torch.Tensor) -> dict[str, torch.Tensor]:  # pyrefly: ignore[bad-override]
        return self.forward(x)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:  # pyrefly: ignore[bad-override]
        x = normalize_for_vgg(x)
        features = {}
        for index, layer in enumerate(self.features):
            x = layer(x)
            if self.layer_names.get(index) in self.layers:
                features[self.layer_names[index]] = x
            if len(features) == len(self.layers):
                break
        return features

    def parameters(self) -> list[torch.Tensor]:
        return [p for p in self.features.parameters() if p.requires_grad]

    def to(self, device: torch.device | str) -> "VggFeatureExtractor":
        self.features.to(device)
        return self
