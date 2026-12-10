import matplotlib.pyplot as plt

from dl_lib.style_transfer.image import (
    convert_to_hwc_numpy,
    denormalize_for_display,
    load_image,
    normalize_for_vgg,
)


def main() -> int:
    images = {
        "content": load_image(
            "DATA/style_transfer/contents/Tuebingen_Neckarfront.jpg", 256
        ),
        "style": load_image("DATA/style_transfer/styles/picasso.jpg", 256),
    }
    normalized = {name: normalize_for_vgg(image) for name, image in images.items()}

    print(f"content image shape: {tuple(images['content'].shape)}")
    print(f"style image shape  : {tuple(images['style'].shape)}")
    print(
        f"content normalized mean/std per channel: {normalized['content'].mean(dim=(1, 2)).tolist()}"
    )
    print(f"{normalized['content'].std(dim=(1, 2)).tolist()}")

    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for row, (name, image) in enumerate(images.items()):
        panels = [
            ("loaded", image),
            ("model input", normalized[name]),
            ("round trip", denormalize_for_display(normalized[name])),
        ]
        for ax, (title, picture) in zip(axes[row], panels):
            ax.imshow(convert_to_hwc_numpy(picture))
            ax.set_title(f"{name} ({title})")
            ax.axis("off")

    fig.tight_layout()
    plt.show()
    return 0
