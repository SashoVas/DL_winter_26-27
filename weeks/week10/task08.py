import torch
import torch.nn.functional as F

from dl_lib.metrics.functional import iou
from dl_lib.vision.functional import (
    compute_boundary_weight_map,
    load_oxford_pet_segmentation,
    weighted_cross_entropy_2d,
)
from dl_lib.vision.segmentation import compute_class_weights
from dl_lib.vision.unet import UNet


def main() -> int:
    images, trimaps = load_oxford_pet_segmentation("train", num_images=500)
    test_images, test_trimaps = load_oxford_pet_segmentation("val", num_images=16)
    class_weights = compute_class_weights(trimaps)
    weight_maps = compute_boundary_weight_map(trimaps, sigma=2)

    losses = {
        "plain cross-entropy": lambda logits, target, _: F.cross_entropy(
            logits, target, weight=class_weights
        ),
        "boundary-weighted CE": weighted_cross_entropy_2d,
    }

    print("loss                     final loss   border IoU")
    for name, loss_fn in losses.items():
        torch.manual_seed(0)
        model = UNet(in_channels=3, num_classes=3, use_skips=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(images, trimaps, weight_maps),
            batch_size=4,
            shuffle=True,
        )
        for _ in range(10):
            model.train()
            for x, y, w in loader:
                optimizer.zero_grad()
                loss = loss_fn(model(x), y, w)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            predictions = model(test_images).argmax(dim=1)
        print(
            f"{name:<22}{loss.item():>12.4f}{iou(test_trimaps, predictions, 2):>13.4f}"
        )
    return 0
