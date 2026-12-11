import matplotlib.pyplot as plt

from dl_lib.style_transfer.feature_extractor import VggFeatureExtractor
from dl_lib.style_transfer.image import (
    load_image,
)


def main() -> int:
    image = load_image("DATA/style_transfer/contents/Tuebingen_Neckarfront.jpg", 256)
    feature_extractor = VggFeatureExtractor(
        ("conv1_1", "conv2_1", "conv3_1", "conv4_2", "conv5_1")
    )
    backbone_params = sum(p.numel() for p in feature_extractor.backbone.parameters())

    print("frozen backbone parameters:", backbone_params)
    print("extractor.parameters():", len(feature_extractor.parameters()))
    print("backbone.training:", feature_extractor.backbone.training)
    print()
    res = feature_extractor(image.unsqueeze(0))
    print("layer      channels    spatial")
    fig, axes = plt.subplots(1, len(res), figsize=(15, 3))
    for ax, (name, activation) in zip(axes, res.items()):
        print(
            f"{name}          {activation.shape[1]}    {activation.shape[-2]}x{activation.shape[-1]}"
        )
        ax.imshow(activation[0].mean(dim=0), cmap="viridis")
        ax.set_title(f"{name}\n{tuple(activation.shape[1:])}")
        ax.axis("off")

    fig.tight_layout()
    plt.show()
    return 0
