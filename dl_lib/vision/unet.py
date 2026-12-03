import torch

from dl_lib.nn.module import Module


class UNet(Module):
    def _build_encoder(self, in_channels: int, base_channels: int):
        self.enc1 = torch.nn.Sequential(
            torch.nn.Conv2d(
                in_channels, base_channels, kernel_size=3, padding=self.padding
            ),
            torch.nn.ReLU(),
            torch.nn.Conv2d(
                base_channels, base_channels, kernel_size=3, padding=self.padding
            ),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
        )
        self.enc2 = torch.nn.Sequential(
            torch.nn.Conv2d(
                base_channels, base_channels * 2, kernel_size=3, padding=self.padding
            ),
            torch.nn.ReLU(),
            torch.nn.Conv2d(
                base_channels * 2,
                base_channels * 2,
                kernel_size=3,
                padding=self.padding,
            ),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
        )
        self.enc3 = torch.nn.Sequential(
            torch.nn.Conv2d(
                base_channels * 2,
                base_channels * 4,
                kernel_size=3,
                padding=self.padding,
            ),
            torch.nn.ReLU(),
            torch.nn.Conv2d(
                base_channels * 4,
                base_channels * 4,
                kernel_size=3,
                padding=self.padding,
            ),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
        )
        self.enc4 = torch.nn.Sequential(
            torch.nn.Conv2d(
                base_channels * 4,
                base_channels * 8,
                kernel_size=3,
                padding=self.padding,
            ),
            torch.nn.ReLU(),
            torch.nn.Conv2d(
                base_channels * 8,
                base_channels * 8,
                kernel_size=3,
                padding=self.padding,
            ),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
        )

    def _build_decoder(self, base_channels: int, num_classes: int):
        decoder_channels = base_channels * 8
        decoder_channels2 = decoder_channels // 2
        decoder_channels3 = decoder_channels2 // 2
        decoder_channels4 = decoder_channels3 // 2

        dec4_in = decoder_channels * 2 if 4 in self.skip_stages else decoder_channels
        self.dec4 = torch.nn.Sequential(
            torch.nn.Conv2d(
                dec4_in, decoder_channels, kernel_size=3, padding=self.padding
            ),
            torch.nn.ReLU(),
            torch.nn.Conv2d(
                decoder_channels, decoder_channels, kernel_size=3, padding=self.padding
            ),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(
                decoder_channels, decoder_channels2, kernel_size=2, stride=2
            ),
        )

        dec3_in = decoder_channels2 * 2 if 3 in self.skip_stages else decoder_channels2
        self.dec3 = torch.nn.Sequential(
            torch.nn.Conv2d(
                dec3_in, decoder_channels2, kernel_size=3, padding=self.padding
            ),
            torch.nn.ReLU(),
            torch.nn.Conv2d(
                decoder_channels2,
                decoder_channels2,
                kernel_size=3,
                padding=self.padding,
            ),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(
                decoder_channels2, decoder_channels3, kernel_size=2, stride=2
            ),
        )

        dec2_in = decoder_channels3 * 2 if 2 in self.skip_stages else decoder_channels3
        self.dec2 = torch.nn.Sequential(
            torch.nn.Conv2d(
                dec2_in, decoder_channels3, kernel_size=3, padding=self.padding
            ),
            torch.nn.ReLU(),
            torch.nn.Conv2d(
                decoder_channels3,
                decoder_channels3,
                kernel_size=3,
                padding=self.padding,
            ),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(
                decoder_channels3, decoder_channels4, kernel_size=2, stride=2
            ),
        )

        dec1_in = decoder_channels4 * 2 if 1 in self.skip_stages else decoder_channels4
        self.dec1 = torch.nn.Sequential(
            torch.nn.Conv2d(
                dec1_in, decoder_channels4, kernel_size=3, padding=self.padding
            ),
            torch.nn.ReLU(),
            torch.nn.Conv2d(
                decoder_channels4,
                decoder_channels4,
                kernel_size=3,
                padding=self.padding,
            ),
            torch.nn.ReLU(),
            torch.nn.Conv2d(decoder_channels4, num_classes, kernel_size=1),
        )

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        base_channels: int = 8,
        use_skips: bool | tuple[int, ...] = (),
        padding: int = 1,
    ):
        super().__init__()
        self.padding = padding
        self.skip_stages = {1, 2, 3, 4} if use_skips is True else set(use_skips or ())

        self._build_encoder(in_channels, base_channels)

        self.bottleneck = torch.nn.Sequential(
            torch.nn.Conv2d(
                base_channels * 8,
                base_channels * 16,
                kernel_size=3,
                padding=self.padding,
            ),
            torch.nn.ReLU(),
            torch.nn.Conv2d(
                base_channels * 16,
                base_channels * 16,
                kernel_size=3,
                padding=self.padding,
            ),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(
                base_channels * 16, base_channels * 8, kernel_size=2, stride=2
            ),
        )

        self._build_decoder(base_channels, num_classes)

    def forward(self, x):
        skips = []
        for enc in (self.enc1, self.enc2, self.enc3, self.enc4):
            x = enc[:-1](x)
            skips.append(x)
            x = enc[-1](x)

        x = self.bottleneck(x)

        for id, dec in zip((4, 3, 2, 1), (self.dec4, self.dec3, self.dec2, self.dec1)):
            if id in self.skip_stages:
                x = torch.cat([self._center_crop(skips[id - 1], x), x], dim=1)
            x = dec(x)

        return x

    @staticmethod
    def _center_crop(skip, x):
        dh = (skip.shape[2] - x.shape[2]) // 2
        dw = (skip.shape[3] - x.shape[3]) // 2
        return skip[:, :, dh : dh + x.shape[2], dw : dw + x.shape[3]]

    def _layers(self) -> list:
        return [
            self.enc1,
            self.enc2,
            self.enc3,
            self.enc4,
            self.bottleneck,
            self.dec4,
            self.dec3,
            self.dec2,
            self.dec1,
        ]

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
