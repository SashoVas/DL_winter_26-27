import argparse

import matplotlib.pyplot as plt

from dl_lib.style_transfer.feature_extractor import VggFeatureExtractor
from dl_lib.style_transfer.image import convert_to_hwc_numpy, load_image
from dl_lib.style_transfer.loss import StyleTransferObjective, make_style_transfer_loss
from dl_lib.style_transfer.optimize import optimize_image

CONTENT_LAYER_WEIGHTS = {
    "conv1_1": 0.5,
    "conv2_1": 0.3,
    "conv3_1": 0.1,
    "conv4_1": 0.05,
    "conv5_1": 0.05,
}
STYLE_LAYER_WEIGHTS = {
    layer: 0.2 for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
}
CONTENT_WEIGHT = 2.0
STYLE_WEIGHT = 2e6
LEARNING_RATE = 0.05


def parse_arguments():
    parser = argparse.ArgumentParser(description="Blend an image with a style.")
    parser.add_argument(
        "--content", default="DATA/style_transfer/contents/Tuebingen_Neckarfront.jpg"
    )
    parser.add_argument("--style", default="DATA/style_transfer/styles/picasso.jpg")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=500)
    args, _ = parser.parse_known_args()
    return args


def stylize(content, style, steps):
    objective = StyleTransferObjective(
        CONTENT_LAYER_WEIGHTS, STYLE_LAYER_WEIGHTS, CONTENT_WEIGHT, STYLE_WEIGHT
    )
    extractor = VggFeatureExtractor(
        (*objective.content_layers, *objective.style_layers)
    )
    loss_fn = make_style_transfer_loss(extractor, content, style, objective)
    return optimize_image(
        content, loss_fn, num_steps=steps, optimizer_kwargs={"lr": LEARNING_RATE}
    )


def main() -> int:
    args = parse_arguments()
    content = load_image(args.content, args.size)
    style = load_image(args.style, args.size)

    result, losses = stylize(content, style, args.steps)
    print(f"combined loss: {losses[0]:.5f} -> {losses[-1]:.5f}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, title, picture in zip(
        axes, ["content", "style", "result"], [content, style, result]
    ):
        ax.imshow(convert_to_hwc_numpy(picture))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    plt.show()
    return 0
