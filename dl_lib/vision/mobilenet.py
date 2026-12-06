from collections.abc import Callable

import torch

from dl_lib.nn.module import Module
from dl_lib.vision.conv import DepthwiseSeparableConv2d


def width_multiplier(channels: int, alpha: float) -> int:
    return max(1, round(channels * alpha))


class MobileNetV1Encoder(Module):
    def __init__(
        self,
        in_channels: int,
        base_channels: int = 8,
        norm: Callable[[int], torch.nn.Module] | None = None,
    ):
        super().__init__()
        self.norm = norm
        self.stem = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, base_channels,
                            kernel_size=3, padding=1),
            *self._norm_relu(base_channels),
        )
        self.stage1 = self._stage(base_channels, 2 * base_channels)
        self.stage2 = self._stage(2 * base_channels, 4 * base_channels)
        self.stage3 = self._stage(4 * base_channels, 8 * base_channels)
        self.stage4 = self._stage(8 * base_channels, 16 * base_channels)

    def _norm_relu(self, channels: int) -> list[torch.nn.Module]:
        norm = [self.norm(channels)] if self.norm is not None else []
        return [*norm, torch.nn.ReLU()]

    def _stage(self, in_channels: int, out_channels: int) -> torch.nn.Sequential:
        return torch.nn.Sequential(
            DepthwiseSeparableConv2d(
                in_channels, out_channels, 3, stride=2, padding=1),
            *self._norm_relu(out_channels),
            DepthwiseSeparableConv2d(
                out_channels, out_channels, 3, stride=1, padding=1
            ),
            *self._norm_relu(out_channels),
        )

    def forward(self, x):  # pyrefly: ignore[bad-override]
        features = []
        for layer in self._layers():
            x = layer(x)
            features.append(x)
        return features

    def _layers(self) -> list:
        return [self.stem, self.stage1, self.stage2, self.stage3, self.stage4]

    def parameters(self) -> list[torch.Tensor]:
        return [p for layer in self._layers() for p in layer.parameters()]

    def train(self):
        for layer in self._layers():
            layer.train()
        return super().train()

    def eval(self):
        for layer in self._layers():
            layer.eval()
        return super().eval()

    def to(self, device):
        for layer in self._layers():
            layer.to(device)
        return self
