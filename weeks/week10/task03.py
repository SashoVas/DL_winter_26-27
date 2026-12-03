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

matplotlib.use("Agg")


def main() -> int:
    images, trimaps = load_oxford_pet_segmentation("train", num_images=4)
    test_images, test_trimaps = load_oxford_pet_segmentation("val", num_images=32)
    model = FcnSegmenter(3, 3, 16, 3)
    losses = train_segmenter(model, images, trimaps, 1000, batch_size=4)
    train_eval = evaluate_segmenter(model, images, trimaps, num_classes=3)
    test_eval = evaluate_segmenter(model, test_images, test_trimaps, num_classes=3)
    print("final training loss:", losses[-1])
    print()
    print("split        mean IoU")
    print(f"train (n=4)    {train_eval['mean_iou']}")
    print(f"val (n=32)     {test_eval['mean_iou']}")
    model.eval()
    with torch.no_grad():
        train_predictions = model(images).argmax(dim=1)

    show_predictions(images, trimaps, train_predictions, max_examples=4)
    plt.show()
    return 0
