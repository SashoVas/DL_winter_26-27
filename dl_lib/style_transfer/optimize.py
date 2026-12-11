from collections.abc import Callable

import torch


def optimize_image(
    image: torch.Tensor,
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
    steps: int = 300,
    optimizer: type[torch.optim.Optimizer] = torch.optim.AdamW,
    **kwargs,
) -> tuple[torch.Tensor, list[float]]:
    image = image.detach().clone().requires_grad_(True)
    optim = optimizer([image], **kwargs)
    losses = []
    for _ in range(steps):
        optim.zero_grad()
        loss = loss_fn(image)
        loss.backward()
        optim.step()
        losses.append(loss.item())
    return image.detach(), losses
