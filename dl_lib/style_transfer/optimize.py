from collections.abc import Callable

import torch


def _evaluate_loss_and_gradient(
    generated: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
    loss_history: list[float],
) -> float:
    optimizer.zero_grad()
    loss = loss_fn(generated)
    loss.backward()
    loss_history.append(loss.item())
    return loss.item()


def optimize_image(
    image: torch.Tensor,
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
    num_steps: int = 300,
    optimizer_cls: type[torch.optim.Optimizer] = torch.optim.AdamW,
    optimizer_kwargs: dict | None = None,
) -> tuple[torch.Tensor, list[float]]:
    generated = image.detach().clone().requires_grad_(True)
    optimizer = optimizer_cls([generated], **(optimizer_kwargs or {}))
    loss_history: list[float] = []
    for _ in range(num_steps):
        _evaluate_loss_and_gradient(generated, optimizer, loss_fn, loss_history)
        optimizer.step()
    return generated.detach(), loss_history
