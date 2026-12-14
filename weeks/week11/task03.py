import matplotlib.pyplot as plt
import torch

from dl_lib.style_transfer.feature_extractor import VggFeatureExtractor
from dl_lib.style_transfer.functional import (
    calculate_content_loss,
    extract_image_features,
)
from dl_lib.style_transfer.image import convert_to_hwc_numpy, load_image
from dl_lib.style_transfer.optimize import optimize_image


def make_content_loss(extractor, target, weights):
    def loss(x):
        return calculate_content_loss(
            extract_image_features(extractor, x), target, weights
        )

    return loss


def main() -> int:
    image = load_image("DATA/style_transfer/contents/Tuebingen_Neckarfront.jpg", 128)
    noise = torch.rand_like(image)

    results = {}
    for layer in ("conv2_1", "conv5_1"):
        weights = {layer: 1.0}
        extractor = VggFeatureExtractor((layer,))
        target = extract_image_features(extractor, image)
        results[layer] = optimize_image(
            noise,
            make_content_loss(extractor, target, weights),
            num_steps=200,
            optimizer_kwargs={"lr": 0.05},
        )

    print(
        f"200 AdamW steps, starting from random noise, {image.shape[1]}x{image.shape[2]}"
    )
    print()
    print("layer          loss (first)    loss (last)  pixel MSE vs original")
    for layer, (result, losses) in results.items():
        pixel_mse = torch.nn.functional.mse_loss(result, image).item()
        print(f"{layer}: {losses[0]}, {losses[-1]}, {pixel_mse}")

    panels = [("original content", image)]
    panels += [
        (f"reconstructed from {layer}", result)
        for layer, (result, _) in results.items()
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, (title, picture) in zip(axes, panels):
        ax.imshow(convert_to_hwc_numpy(picture))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(6, 3))
    for layer, (_, losses) in results.items():
        ax.plot(losses, label=layer)
    ax.set(
        yscale="log",
        title="content loss while reconstructing from noise",
        xlabel="optimizer step",
        ylabel="loss (log scale)",
    )
    ax.legend()
    fig.tight_layout()
    plt.show()
    return 0
