import time

import torch

from dl_lib.vision.functional import (
    compute_transposed_conv2d,
    pixel_shuffle_upsample,
    upsample_bilinear_conv,
    upsample_nearest_conv,
)


def measure_latency_ms(fn) -> float:
    with torch.no_grad():
        start = time.time()
        fn()
        end = time.time()
    return (end - start) * 1000


def main() -> int:
    torch.manual_seed(0)
    channels, size, k = 8, 16, 3
    x = torch.randn(1, channels, size, size)

    conv_weight = torch.randn(channels, channels, k, k)
    transposed_weight = torch.randn(channels, channels, 2, 2)
    shuffle_weight = torch.randn(channels * 2**2, channels, k, k)

    pool = torch.nn.MaxPool2d(2, return_indices=True)
    unpool = torch.nn.MaxUnpool2d(2)
    pooled, indices = pool(x)

    variants = [
        (
            "nearest+conv",
            lambda: upsample_nearest_conv(x, conv_weight),
            conv_weight.numel(),
        ),
        (
            "bilinear+conv",
            lambda: upsample_bilinear_conv(x, conv_weight),
            conv_weight.numel(),
        ),
        (
            "transposed conv",
            lambda: compute_transposed_conv2d(x, transposed_weight, stride=2),
            transposed_weight.numel(),
        ),
        (
            "pixel shuffle",
            lambda: pixel_shuffle_upsample(x, shuffle_weight),
            shuffle_weight.numel(),
        ),
        ("max unpooling", lambda: unpool(pooled, indices), 0),
    ]

    print(f"input: {x.shape}")
    print("variant                output shape   parameters   latency (ms)")
    for name, fn, num_params in variants:
        latency = measure_latency_ms(fn)
        print(f"{name:<16}{tuple(fn().shape)!s:>18}{num_params:>13,}{latency:>15.3f}")
    return 0
