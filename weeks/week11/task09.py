import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from dl_lib.style_transfer.feature_extractor import VggFeatureExtractor
from dl_lib.style_transfer.image import (
    convert_to_hwc_numpy,
    load_image,
    resize_to_match,
)
from dl_lib.style_transfer.loss import StyleTransferObjective, make_style_transfer_loss
from dl_lib.style_transfer.optimize import optimize_image


def save_to_csv(data: list[list], file_path: Path) -> None:
    with open(file_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerows(data)


scaled_weights = {
    "conv1_1": 0.5,
    "conv2_1": 0.3,
    "conv3_1": 0.1,
    "conv4_1": 0.05,
    "conv5_1": 0.05,
}


def baseline(content, style):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, title, picture in zip(
        axes, ["content photo", "style painting", "result"], [content, style, content]
    ):
        ax.imshow(convert_to_hwc_numpy(picture))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    plt.savefig("results/week11/task09/baseline_result.png")


def main() -> int:
    content = load_image("DATA/style_transfer/contents/Tuebingen_Neckarfront.jpg", 256)
    style = load_image(
        "DATA/style_transfer/styles/VanGogh-starry_night_ballance1.jpg", 256
    )

    models: dict = {
        "content one layer": [
            {"conv1_1": 1.0},
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            "content",
            2.0,
            2e6,
            500,
            0.05,
        ],
        "style one layer": [
            {"conv1_1": 1.0},
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            "style",
            2.0,
            2e6,
            500,
            0.05,
        ],
        "noise one layer": [
            {"conv1_1": 1.0},
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            "noise",
            2.0,
            2e6,
            500,
            0.05,
        ],
        "content": [
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            "content",
            1.0,
            2e6,
            500,
            0.05,
        ],
        "style": [
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            "style",
            1.0,
            2e6,
            500,
            0.05,
        ],
        "noise": [
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            "noise",
            1.0,
            2e6,
            500,
            0.05,
        ],
        "content content intense": [
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            "content",
            2.0,
            2e6,
            500,
            0.05,
        ],
        "style content intense": [
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            "style",
            2.0,
            2e6,
            500,
            0.05,
        ],
        "noise content intense": [
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            "noise",
            2.0,
            2e6,
            500,
            0.05,
        ],
        "content scaled weights content intense": [
            scaled_weights,
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            "content",
            2.0,
            2e6,
            500,
            0.05,
        ],
        "style scaled weights content intense": [
            scaled_weights,
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            "style",
            2.0,
            2e6,
            500,
            0.05,
        ],
        "noise scaled weights content intense": [
            scaled_weights,
            {
                layer: 0.2
                for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
            },
            "noise",
            2.0,
            2e6,
            500,
            0.05,
        ],
    }
    results = {}

    for model_name, (
        content_weights,
        style_weights,
        initial_image,
        content_weight,
        style_weight,
        steps,
        lr,
    ) in models.items():
        print(content_weights)
        result = {}
        objective = StyleTransferObjective(
            content_weights, style_weights, content_weight, style_weight
        )
        extractor = VggFeatureExtractor(
            (*objective.content_layers, *objective.style_layers)
        )

        if initial_image == "content":
            image = content.clone()
        elif initial_image == "style":
            image = resize_to_match(style.clone(), content)
        elif initial_image == "noise":
            image = torch.rand_like(content)
        else:
            raise ValueError(f"unknown initial image: {initial_image}")

        loss_fn = make_style_transfer_loss(extractor, content, style, objective)
        resulting_image, losses = optimize_image(
            image, loss_fn, num_steps=steps, optimizer_kwargs={"lr": lr}
        )
        print(f"combined loss: {losses[0]} -> {losses[-1]}")

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, title, picture in zip(
            axes,
            ["content photo", "style painting", "result"],
            [content, style, resulting_image],
        ):
            ax.imshow(convert_to_hwc_numpy(picture))
            ax.set_title(title)
            ax.axis("off")
        fig.tight_layout()
        plt.savefig(f"results/week11/task09/{model_name}_result.png")
        results["Steps"] = steps
        results["Learning Rate"] = lr
        results["Initial_image"] = initial_image
        results["Content Weights"] = content_weights
        results["Style Weights"] = style_weights
        results["Losses"] = losses

        results[model_name] = result

    save_to_csv(
        [
            [
                "Model Name",
                "Steps",
                "Learning Rate",
                "Content Weights",
                "Style Weights",
                "Initial Image",
                "Losses",
            ],
            *[
                [
                    model_name,
                    results["Steps"],
                    results["Learning Rate"],
                    results["Content Weights"],
                    results["Style Weights"],
                    results["Initial_image"],
                    results["Losses"],
                ]
                for model_name in models
            ],
        ],
        Path("results/week11/task09/results_scaled_weights_content_intense.csv"),
    )
    return 0
