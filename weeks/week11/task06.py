import matplotlib.pyplot as plt
import torch

from dl_lib.style_transfer.feature_extractor import VggFeatureExtractor
from dl_lib.style_transfer.functional import (
    calculate_style_loss,
    extract_image_features,
)
from dl_lib.style_transfer.image import convert_to_hwc_numpy, load_image
from dl_lib.style_transfer.loss import build_style_grams
from dl_lib.style_transfer.optimize import optimize_image

STYLE_LAYER_WEIGHTS = {
    layer: 0.2 for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
}


def main() -> int:
    style = load_image("DATA/style_transfer/styles/picasso.jpg", 128)
    torch.manual_seed(0)
    noise = torch.rand(3, 128, 128)

    layers = list(STYLE_LAYER_WEIGHTS)
    extractor = VggFeatureExtractor(tuple(layers))
    target_grams = build_style_grams(extract_image_features(extractor, style), layers)

    def style_loss(image: torch.Tensor) -> torch.Tensor:
        return calculate_style_loss(
            extract_image_features(extractor, image), target_grams, STYLE_LAYER_WEIGHTS
        )

    result, losses = optimize_image(
        noise, style_loss, num_steps=300, optimizer_kwargs={"lr": 0.5}
    )
    print(f"style_loss: {losses[0]} -> {losses[-1]}")

    panels = [
        ("starting noise", noise),
        ("style painting", style),
        ("synthesized texture", result),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, (title, picture) in zip(axes, panels):
        ax.imshow(convert_to_hwc_numpy(picture))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(losses, label="style loss")
    ax.set(
        yscale="log",
        title="style loss while synthesizing a texture from noise",
        xlabel="optimizer step",
        ylabel="loss (log scale)",
    )
    ax.legend()
    fig.tight_layout()
    plt.show()
    return 0
