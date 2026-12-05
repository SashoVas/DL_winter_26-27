import torch

from dl_lib.nn.normalization import GroupNorm2d


def main() -> int:
    x = torch.randn(2, 4, 3, 3)

    whole_chw = GroupNorm2d(num_groups=1, num_channels=4)(x)
    per_pixel = torch.nn.LayerNorm(4)(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    print("max abs difference:", (whole_chw - per_pixel).abs().max().item())
    print("same result?", torch.allclose(whole_chw, per_pixel, atol=1e-4))
    return 0
