import matplotlib.pyplot as plt

from dl_lib.vision.functional import load_oxford_pet_segmentation, make_overlay


def main() -> int:
    images, trimaps = load_oxford_pet_segmentation("train", num_images=4)
    overlays = make_overlay(images, trimaps)
    fig, axes = plt.subplots(4, 3, figsize=(9, 3 * 4))

    for row, (image, trimap, overlay) in enumerate(zip(images, trimaps, overlays)):
        panels = [
            ("image", image.permute(1, 2, 0)),
            ("trimap", trimap),
            ("overlay", overlay.permute(1, 2, 0)),
        ]
        for col, (title, picture) in enumerate(panels):
            ax = axes[row, col]
            if title == "trimap":
                ax.imshow(picture, vmin=0, vmax=2)
            else:
                ax.imshow(picture)
            ax.set_title(title)
            ax.axis("off")

    fig.tight_layout()
    plt.show()
    return 0
