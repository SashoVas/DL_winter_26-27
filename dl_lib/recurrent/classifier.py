import torch

from dl_lib.nn.module import Module
from dl_lib.recurrent.cells import RecurrentCell, draw_uniform_weights
from dl_lib.recurrent.functional import unroll


class SequenceClassifier(Module):
    def __init__(self, cell: RecurrentCell, n_classes: int, seed: int):
        super().__init__()
        self.cell = cell
        self.n_classes = n_classes
        generator = torch.Generator().manual_seed(seed)
        self.weight = draw_uniform_weights(
            (n_classes, cell.hidden_size), cell.hidden_size, generator
        ).requires_grad_()
        self.bias = torch.zeros(n_classes).requires_grad_()

    def logits_from(self, last_hidden: torch.Tensor) -> torch.Tensor:
        return last_hidden @ self.weight.T + self.bias

    def __call__(self, xs: torch.Tensor, labels: torch.Tensor | None = None) -> dict:
        return self.forward(xs, labels)

    def forward(  # pyrefly: ignore[bad-override]
        self, xs: torch.Tensor, labels: torch.Tensor | None = None
    ) -> dict:
        result = {"logits": self.logits_from(unroll(self.cell, xs)[-1])}
        if labels is not None:
            result["loss"] = torch.nn.functional.cross_entropy(result["logits"], labels)
        return result

    def collect_parameters(self) -> list:
        return [*self.cell.collect_parameters(), self.weight, self.bias]

    def to(self, device) -> Module:
        self.cell.to(device)

        self.weight = self.weight.to(device)
        self.bias = self.bias.to(device)
        return self
