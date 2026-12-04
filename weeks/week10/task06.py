import torch

from dl_lib.metrics.functional import iou, mean_iou
from dl_lib.vision.functional import load_oxford_pet_segmentation
from dl_lib.vision.segmentation import train_segmenter
from dl_lib.vision.unet import UNet


def main() -> int:
    torch.manual_seed(0)
    images, trimaps = load_oxford_pet_segmentation("train", num_images=16)
    test_images, test_trimaps = load_oxford_pet_segmentation(
        "val", num_images=16)

    configs = [
        ("no skips", False),
        ("one skip (e1 <-> dec1, finest resolution)", (1,)),
        ("all skips", True),
    ]

    print(f"{'skips':<44}{'mean IoU':>8}{'border IoU':>13}")
    for name, use_skips in configs:
        model = UNet(in_channels=3, num_classes=3, use_skips=use_skips)
        train_segmenter(model, images, trimaps, 150, batch_size=4)

        model.eval()
        with torch.no_grad():
            predictions = model(test_images).argmax(dim=1)

        print(
            f"{name:<44}"
            f"{mean_iou(test_trimaps, predictions, 3):>8.4f}"
            f"{iou(test_trimaps, predictions, 2):>13.4f}"
        )
    return 0
