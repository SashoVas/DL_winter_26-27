import torch

from dl_lib.vision.unet import UNet, derive_parameter_count


def main() -> int:
    model = UNet(
        in_channels=1, num_classes=2, base_channels=64, padding=0, transposed_up=True
    )
    x = torch.randn(1, 1, 572, 572)

    names = [
        "enc1",
        "enc2",
        "enc3",
        "enc4",
        "bottleneck",
        "up4",
        "dec4",
        "up3",
        "dec3",
        "up2",
        "dec2",
        "up1",
        "dec1",
        "final_conv",
    ]
    shapes = {"input": tuple(x.shape)}
    for name in names:
        module = getattr(model, name)
        target = module[-2] if name.startswith("enc") else module
        target.register_forward_hook(
            lambda m, i, o, name=name: shapes.update({name: tuple(o.shape)})
        )

    with torch.no_grad():
        output = model(x)

    print("stage                    output shape")
    for name, shape in shapes.items():
        print(f"{name:<12}{shape!s:>21}")
    print()
    print(f"final output shape: {output.shape} (expected: (1, 2, 388, 388))")
    print()
    print("                    parameters")
    print(f"{'measured':<12}{derive_parameter_count(64, 1, 2):>18,}")
    print(f"{'paper':<12}{31_030_000:>18,}")
    return 0
