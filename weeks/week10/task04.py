import time

import matplotlib
import matplotlib.pyplot as plt
import torch

from dl_lib.vision.functional import load_oxford_pet_segmentation
from dl_lib.vision.segmentation import (
    FcnSegmenter,
    evaluate_segmenter,
    show_predictions,
    train_segmenter,
)
from dl_lib.vision.unet import UNet

matplotlib.use("Agg")


def main() -> int:
    images, trimaps = load_oxford_pet_segmentation("train", num_images=16)
    test_images, test_trimaps = load_oxford_pet_segmentation("val", num_images=1)
    model = FcnSegmenter(3, 3, 16, 3)
    start = time.time()
    train_segmenter(model, images, trimaps, 100, batch_size=4)
    end = time.time()
    test_eval = evaluate_segmenter(model, test_images, test_trimaps, num_classes=3)
    print("model                ms/epoch   mean IoU")
    print(
        f"FcnSegmenter           {(end - start) / 100 * 1000}     {test_eval['mean_iou']:.4f}"
    )

    model = UNet(in_channels=3, num_classes=3, use_skips=False)
    start = time.time()
    train_segmenter(model, images, trimaps, 100, batch_size=4)
    end = time.time()
    test_eval = evaluate_segmenter(model, test_images, test_trimaps, num_classes=3)
    print(
        f"UNet, no skips        {(end - start) / 100 * 1000}     {test_eval['mean_iou']:.4f}"
    )

    model.eval()
    with torch.no_grad():
        train_predictions = model(images).argmax(dim=1)

    show_predictions(images, trimaps, train_predictions, max_examples=4)
    plt.show()
    return 0
