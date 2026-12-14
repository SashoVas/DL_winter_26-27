from dl_lib.style_transfer.feature_extractor import VggFeatureExtractor
from dl_lib.style_transfer.functional import (
    calculate_style_grams,
    calculate_style_loss,
    calculate_style_loss_terms,
    extract_image_features,
)
from dl_lib.style_transfer.image import load_image, resize_to_match

STYLE_LAYER_WEIGHTS = {
    layer: 0.2 for layer in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
}


def main() -> int:
    content = load_image("DATA/style_transfer/contents/Tuebingen_Neckarfront.jpg", 256)
    style = resize_to_match(
        load_image("DATA/style_transfer/styles/picasso.jpg", 256), content
    )

    layers = list(STYLE_LAYER_WEIGHTS)
    extractor = VggFeatureExtractor(tuple(layers))
    content_activations = extract_image_features(extractor, content)
    style_activations = extract_image_features(extractor, style)
    style_grams = calculate_style_grams(style_activations, layers)

    self_loss = calculate_style_loss(
        style_activations, style_grams, STYLE_LAYER_WEIGHTS
    )
    cross_loss = calculate_style_loss(
        content_activations, style_grams, STYLE_LAYER_WEIGHTS
    )
    terms = calculate_style_loss_terms(
        content_activations, style_grams, STYLE_LAYER_WEIGHTS
    )

    print(f"style layers and weights: {STYLE_LAYER_WEIGHTS}")
    print()
    print("calculate_style_loss(style vs itself):", self_loss.item())
    print("calculate_style_loss(content vs style):", cross_loss.item())
    print("layer        weighted term (content vs style)")
    for layer, term in terms.items():
        print(f"{layer}: {term.item()}")
    return 0
