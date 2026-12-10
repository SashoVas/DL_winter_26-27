import matplotlib.pyplot as plt

from dl_lib.style_transfer.feature_extractor import VggFeatureExtractor
from dl_lib.style_transfer.functional import (
    calculate_gram_matrix,
    extract_image_features,
)
from dl_lib.style_transfer.image import load_image, resize_to_match


def main() -> int:
    content = load_image("DATA/style_transfer/contents/Tuebingen_Neckarfront.jpg", 256)
    style = load_image("DATA/style_transfer/styles/picasso.jpg", 256)
    style = resize_to_match(style, content)

    extractor = VggFeatureExtractor(("conv1_1",))
    grams = {
        name: calculate_gram_matrix(
            extract_image_features(extractor, image)["conv1_1"]
        )[0]
        for name, image in (("content", content), ("style", style))
    }

    print(f"gram shape per image: {grams['content'].shape}")

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, (name, gram) in zip(axes, grams.items()):
        ax.imshow(gram, cmap="magma")
        ax.set_title(f"{name} gram (conv1_1)")
    fig.tight_layout()
    plt.show()
    return 0
