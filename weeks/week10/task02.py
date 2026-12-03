import torch

from dl_lib.metrics.functional import iou, mean_iou, pixel_accuracy
from dl_lib.vision.functional import load_oxford_pet_segmentation


def main() -> int:
    _, trimaps = load_oxford_pet_segmentation("train", num_images=8)
    always_background = torch.zeros(trimaps.shape)

    print("Always predicting 'background':")
    print("class             IoU")
    print(f"background     {iou(trimaps, always_background, 0)}")
    print(f"pet            {iou(trimaps, always_background, 1)}")
    print(f"border         {iou(trimaps, always_background, 2)}")
    print()
    print("pixel accuracy:", pixel_accuracy(trimaps, always_background))
    print("mean IoU:      ", mean_iou(trimaps, always_background, 3))
    return 0
