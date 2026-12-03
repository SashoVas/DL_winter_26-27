from collections.abc import Callable

import torch
from matplotlib.figure import Figure

from dl_lib.metrics.functional import mean_iou, pixel_accuracy
from dl_lib.nn.module import Module
from dl_lib.vision.functional import compute_receptive_field


class FcnSegmenter(Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        hidden_channels: int = 16,
        num_layers: int = 3,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.layers = torch.nn.Sequential(
            torch.nn.Conv2d(
                in_channels, hidden_channels, kernel_size=3, padding=1, stride=1
            ),
            torch.nn.ReLU(),
            *[
                layer
                for _ in range(num_layers - 1)
                for layer in (
                    torch.nn.Conv2d(
                        hidden_channels, hidden_channels, kernel_size=3, padding=1
                    ),
                    torch.nn.ReLU(),
                )
            ],
            torch.nn.Conv2d(
                hidden_channels, num_classes, kernel_size=1, padding=0, stride=1
            ),
        )

    def forward(self, x: torch.Tensor):
        return self.layers(x)

    def eval(self):
        self.layers.eval()
        return super().eval()

    def train(self):
        self.layers.train()
        return super().train()

    def to(self, device):
        self.layers.to(device)
        return self

    def receptive_field(self) -> int:
        return compute_receptive_field([(3, 1)] * (self.num_layers))

    def parameters(self) -> list[torch.Tensor]:
        return list(self.layers.parameters())


def compute_class_weights(masks: torch.Tensor):
    counts = torch.bincount(masks.flatten()).float()
    return torch.ones_like(counts) / counts


def train_segmenter(
    model: FcnSegmenter,
    images: torch.Tensor,
    masks: torch.Tensor,
    num_epochs: int,
    batch_size: int = 8,
    lr: float = 0.001,
    optimizer_cls: Callable[..., torch.optim.Optimizer] = torch.optim.AdamW,
    weight_decay: float = 0.01,
) -> list:
    losses = []
    loss_fn = torch.nn.CrossEntropyLoss(weight=compute_class_weights(masks))
    optimizer = optimizer_cls(model.parameters(), lr=lr, weight_decay=weight_decay)
    data_loader = torch.utils.data.DataLoader(
        dataset=torch.utils.data.TensorDataset(images, masks),
        batch_size=batch_size,
        shuffle=True,
    )
    for _ in range(num_epochs):
        model.train()

        for (
            batch_images,
            batch_masks,
        ) in data_loader:
            optimizer.zero_grad()
            output = model(batch_images)
            loss = loss_fn(output, batch_masks)
            loss.backward()
            optimizer.step()
        losses.append(loss.item())

    return losses


def evaluate_segmenter(
    model: Module,
    images: torch.Tensor,
    masks: torch.Tensor,
    num_classes: int,
) -> dict:
    model.eval()
    outputs = torch.argmax(model(images), dim=-3)
    return {
        "pixel_accuracy": pixel_accuracy(masks, outputs),
        "mean_iou": mean_iou(masks, outputs, num_classes=num_classes),
    }


def show_predictions(
    images: torch.Tensor,
    masks: torch.Tensor,
    predictions: torch.Tensor,
    max_examples: int,
) -> Figure:
    num_rows = min(max_examples, images.shape[0])
    fig = Figure(figsize=(9, 3 * num_rows))
    axes = fig.subplots(num_rows, 3, squeeze=False)

    for row in range(num_rows):
        panels = [
            ("image", images[row].permute(1, 2, 0)),
            ("ground truth", masks[row]),
            ("prediction", predictions[row]),
        ]
        for col, (title, picture) in enumerate(panels):
            ax = axes[row, col]
            if title == "image":
                ax.imshow(picture)
            else:
                ax.imshow(picture, vmin=0, vmax=2)
            ax.set_title(title)
            ax.axis("off")

    fig.tight_layout()
    return fig
