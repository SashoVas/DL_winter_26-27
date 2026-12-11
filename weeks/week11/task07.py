import matplotlib.pyplot as plt
import torch

from dl_lib.style_transfer.feature_extractor import VggFeatureExtractor
from dl_lib.style_transfer.image import convert_to_hwc_numpy, load_image
from dl_lib.style_transfer.loss import StyleTransferObjective, make_style_transfer_loss
from dl_lib.style_transfer.optimize import optimize_image


def main() -> int:
    content = load_image(
        "DATA/style_transfer/contents/Tuebingen_Neckarfront.jpg", 256)
    style = load_image("DATA/style_transfer/styles/picasso.jpg", 256)

    style_weights = {
        layer: 0.2 for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
    }
    objective = StyleTransferObjective(
        {"conv4_2": 1.0}, style_weights, 1.0, 1e6)
    extractor = VggFeatureExtractor(
        (*objective.content_layers(), *objective.style_layers())
    )
    loss_fn = make_style_transfer_loss(extractor, content, style, objective)
    # noise = torch.rand_like(content)
    result, losses = optimize_image(content, loss_fn, steps=500, lr=0.05)
    print(f"combined loss: {losses[0]} -> {losses[-1]}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, title, picture in zip(
        axes, ["content photo", "style painting",
               "result"], [content, style, result]
    ):
        ax.imshow(convert_to_hwc_numpy(picture))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    plt.show()
    return 0
