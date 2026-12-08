import csv
import time
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import tv_tensors
from torchvision.transforms import v2

from dl_lib.metrics.functional import iou, mean_iou, pixel_accuracy
from dl_lib.vision.functional import load_oxford_pet_segmentation
from dl_lib.vision.segmentation import compute_class_weights
from dl_lib.vision.unet import UNet


class AugmentedSegmentationDataset(Dataset):
    def __init__(self, images: torch.Tensor, masks: torch.Tensor, transform):
        self.images = images
        self.masks = masks
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image = tv_tensors.Image(self.images[index])
        mask = tv_tensors.Mask(self.masks[index])
        image, mask = self.transform(image, mask)
        return image.as_subclass(torch.Tensor), mask.as_subclass(torch.Tensor)


TRAIN_TRANSFORM = v2.Compose(
    [
        v2.RandomHorizontalFlip(),
        v2.RandomResizedCrop(
            (128, 128), scale=(0.6, 1.0), ratio=(0.8, 1.25), antialias=True
        ),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
    ]
)
NUM_CLASSES = 3
BORDER_CLASS = 2
RESULTS_DIR = Path("results/week10")


def get_device() -> torch.device:
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "xpu"
        if torch.xpu.is_available()
        else "cpu"
    )


def test_model(model, test_dataloader, criterion):
    device = get_device()
    model.eval()

    total_loss = 0.0
    total_samples = 0
    targets, predictions = [], []
    with torch.no_grad():
        for images, masks in test_dataloader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)

            batch_size = masks.size(0)
            total_loss += criterion(outputs, masks).item() * batch_size
            total_samples += batch_size
            targets.append(masks.cpu())
            predictions.append(outputs.argmax(dim=1).cpu())

    target, prediction = torch.cat(targets), torch.cat(predictions)
    return (
        mean_iou(target, prediction, NUM_CLASSES),
        iou(target, prediction, BORDER_CLASS),
        pixel_accuracy(target, prediction),
        total_loss / total_samples,
    )


def show_examples(model, images, masks, k=3):
    model.eval()
    with torch.no_grad():
        preds = torch.cat(
            [model(x.to(get_device())).argmax(1).cpu() for x in images.split(32)]
        )
    scores = torch.tensor(
        [mean_iou(m, p, NUM_CLASSES) for m, p in zip(masks, preds)]
    ).nan_to_num()
    order = scores.argsort(descending=True)
    _, axes = plt.subplots(2 * k, 3, figsize=(9, 3 * 2 * k))
    for row, i in zip(axes, torch.cat([order[:k], order[-k:]])):
        for ax, img, title in zip(
            row,
            [images[i].permute(1, 2, 0), masks[i], preds[i]],
            ["image", "ground truth", f"prediction (mIoU {scores[i]:.2f})"],
        ):
            ax.imshow(img, vmin=0, vmax=NUM_CLASSES - 1)
            ax.set_title(title)
            ax.axis("off")
    plt.tight_layout()
    plt.show()


def train_model(
    model,
    optimizer: torch.optim.Optimizer,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    criterion: torch.nn.Module,
    num_epochs: int = 20,
    early_stopping_patience: int = 3,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> dict:
    device = get_device()
    train_losses, val_losses, val_mean_ious = [], [], []
    best = {"val_loss": float("inf")}
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        total_samples = 0
        for images, masks in train_dataloader:
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()
            loss = criterion(model(images), masks)
            loss.backward()
            optimizer.step()
            batch_size = masks.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

        train_loss = running_loss / total_samples
        val_mean_iou, val_border_iou, val_pixel_accuracy, val_loss = test_model(
            model, val_dataloader, criterion
        )
        if scheduler is not None:
            print("  scheduler step")
            scheduler.step(val_loss) if isinstance(
                scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ) else scheduler.step()
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_mean_ious.append(val_mean_iou)

        if val_loss < best["val_loss"]:
            best = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_mean_iou": val_mean_iou,
                "val_border_iou": val_border_iou,
                "val_pixel_accuracy": val_pixel_accuracy,
            }
            patience_counter = 0
        else:
            patience_counter += 1

        print(
            f"  epoch {epoch + 1}/{num_epochs}: train loss {train_loss:.4f}, "
            f"val loss {val_loss:.4f}, val mIoU {val_mean_iou:.4f}, "
            f"val border IoU {val_border_iou:.4f}"
        )
        if patience_counter >= early_stopping_patience:
            print(f"  early stopping after {epoch + 1} epochs")
            break

    return {
        **best,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_mean_ious": val_mean_ious,
    }


def save_to_csv(data: list[list], file_path: Path) -> None:
    with open(file_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerows(data)


def main() -> int:
    device = get_device()
    print(f"Using {device}")
    torch.manual_seed(0)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    images, trimaps = load_oxford_pet_segmentation("train")
    val_images, val_trimaps = load_oxford_pet_segmentation("val", num_images=150)
    test_images, test_trimaps = load_oxford_pet_segmentation("val", offset=150)
    train_dataloader = DataLoader(
        AugmentedSegmentationDataset(images, trimaps, TRAIN_TRANSFORM),
        batch_size=16,
        shuffle=True,
    )
    val_dataloader = DataLoader(TensorDataset(val_images, val_trimaps), batch_size=32)
    test_dataloader = DataLoader(
        TensorDataset(test_images, test_trimaps), batch_size=32
    )
    criterion = torch.nn.CrossEntropyLoss(
        weight=compute_class_weights(trimaps).to(device)
    )

    # batch_norm = torch.nn.BatchNorm2d
    # models: dict[str, Callable[[], UNet]] = {
    #    "no norm": lambda: UNet(3, NUM_CLASSES),
    #    "BatchNorm": lambda: UNet(3, NUM_CLASSES, norm=batch_norm),
    #    "GroupNorm (4 groups)": lambda: UNet(
    #        3, NUM_CLASSES, norm=lambda c: torch.nn.GroupNorm(4, c)
    #    ),
    #    "InstanceNorm": lambda: UNet(
    #        3, NUM_CLASSES, norm=lambda c: torch.nn.InstanceNorm2d(c, affine=True)
    #    ),
    #    "LayerNorm (GroupNorm, 1 group)": lambda: UNet(
    #        3, NUM_CLASSES, norm=lambda c: torch.nn.GroupNorm(1, c)
    #    ),
    #    "separable, no norm": lambda: UNet(3, NUM_CLASSES, separable=True),
    #    "separable + BatchNorm": lambda: UNet(
    #        3, NUM_CLASSES, separable=True, norm=batch_norm
    #    ),
    #    "MobileNet encoder + BatchNorm": lambda: UNet(
    #        3, NUM_CLASSES, norm=batch_norm,
    #        encoder=MobileNetV1Encoder(3, 8, norm=batch_norm),
    #    ),
    # }
    # models: dict[str, Callable[[], UNet]] = {
    #   "no norm": lambda: UNet(3, NUM_CLASSES, transposed_up=True),
    #   "BatchNorm": lambda: UNet(3, NUM_CLASSES, norm=batch_norm, transposed_up=True),
    #   "GroupNorm (4 groups)": lambda: UNet(
    #       3, NUM_CLASSES, norm=lambda c: torch.nn.GroupNorm(4, c), transposed_up=True
    #   ),
    #   "InstanceNorm": lambda: UNet(
    #       3, NUM_CLASSES, norm=lambda c: torch.nn.InstanceNorm2d(c, affine=True), transposed_up=True
    #   ),
    #   "LayerNorm (GroupNorm, 1 group)": lambda: UNet(
    #       3, NUM_CLASSES, norm=lambda c: torch.nn.GroupNorm(1, c), transposed_up=True
    #   ),
    #   "separable, no norm": lambda: UNet(3, NUM_CLASSES, separable=True, transposed_up=True),
    #   "separable + BatchNorm": lambda: UNet(
    #       3, NUM_CLASSES, separable=True, norm=batch_norm, transposed_up=True
    #   ),
    #   "MobileNet encoder + BatchNorm": lambda: UNet(
    #       3, NUM_CLASSES, norm=batch_norm, transposed_up=True,
    #       encoder=MobileNetV1Encoder(3, 8, norm=batch_norm),
    #   ),
    # }
    # models: dict[str, Callable[[], UNet]] = {
    #    "BatchNorm b16": lambda: UNet(3, NUM_CLASSES, norm=batch_norm, transposed_up=True, base_channels=16),
    #    "GroupNorm (4 groups) b16": lambda: UNet(
    #        3, NUM_CLASSES, norm=lambda c: torch.nn.GroupNorm(4, c), transposed_up=True, base_channels=16
    #    ),
    #    "InstanceNorm b16": lambda: UNet(
    #        3, NUM_CLASSES, norm=lambda c: torch.nn.InstanceNorm2d(c, affine=True), transposed_up=True, base_channels=16
    #    ),
    #    "BatchNorm b32": lambda: UNet(3, NUM_CLASSES, norm=batch_norm, transposed_up=True, base_channels=32),
    #    "GroupNorm (4 groups) b32": lambda: UNet(
    #        3, NUM_CLASSES, norm=lambda c: torch.nn.GroupNorm(4, c), transposed_up=True, base_channels=32
    #    ),
    #    "InstanceNorm b32": lambda: UNet(
    #        3, NUM_CLASSES, norm=lambda c: torch.nn.InstanceNorm2d(c, affine=True), transposed_up=True, base_channels=32
    #    ),
    # }
    # models: dict[str, Callable[[], UNet]] = {
    #    "BatchNorm b64": lambda: UNet(
    #        3, NUM_CLASSES, norm=batch_norm, transposed_up=True, base_channels=64
    #    ),
    #    "GroupNorm (4 groups) b64": lambda: UNet(
    #        3,
    #        NUM_CLASSES,
    #        norm=lambda c: torch.nn.GroupNorm(4, c),
    #        transposed_up=True,
    #        base_channels=64,
    #    ),
    #    "InstanceNorm b64": lambda: UNet(
    #        3,
    #        NUM_CLASSES,
    #        norm=lambda c: torch.nn.InstanceNorm2d(c, affine=True),
    #        transposed_up=True,
    #        base_channels=64,
    #    ),
    # }

    models: dict[str, Callable[[], UNet]] = {
        "InstanceNorm b32": lambda: UNet(
            3,
            NUM_CLASSES,
            norm=lambda c: torch.nn.InstanceNorm2d(c, affine=True),
            transposed_up=True,
            base_channels=32,
        ),
    }
    results = {}
    for name, build in models.items():
        print(f"=================== {name} ===================")
        torch.manual_seed(0)
        model = build().to(device)
        start = time.time()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        result = train_model(
            model,
            optimizer,
            train_dataloader,
            val_dataloader,
            criterion,
            num_epochs=40,
            early_stopping_patience=6,
            scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, factor=0.5, patience=2
            ),
        )
        result["seconds"] = time.time() - start
        result["parameters"] = sum(p.numel() for p in model.parameters())
        result["test_mean_iou"], result["test_border_iou"], _, _ = test_model(
            model, test_dataloader, criterion
        )
        show_examples(model, test_images, test_trimaps)

        results[name] = result
        del model

    save_to_csv(
        [
            [
                "model",
                "parameters",
                "best epoch",
                "val mIoU",
                "val border IoU",
                "test mIoU",
                "test border IoU",
                "train losses",
                "val losses",
                "val mIoUs",
            ]
        ]
        + [
            [
                name,
                r["parameters"],
                r["epoch"],
                r["val_mean_iou"],
                r["val_border_iou"],
                r["test_mean_iou"],
                r["test_border_iou"],
                r["train_losses"],
                r["val_losses"],
                r["val_mean_ious"],
            ]
            for name, r in results.items()
        ],
        RESULTS_DIR / "task11_5.csv",
    )
    return 0
