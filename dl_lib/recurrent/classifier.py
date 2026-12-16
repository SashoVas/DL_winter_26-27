import torch

from dl_lib.nn.module import Module
from dl_lib.recurrent.cells import RecurrentCell, draw_uniform_weights
from dl_lib.recurrent.rnn import RNN


class SequenceClassifier(Module):
    def __init__(
        self,
        cell: RecurrentCell,
        n_classes: int,
        seed: int,
        upper_cells: list[RecurrentCell] | None = None,
    ):
        super().__init__()
        self.cell = cell
        self.layers = [cell, *(upper_cells or [])]
        self.rnn = RNN(self.layers)
        self.n_classes = n_classes
        generator = torch.Generator().manual_seed(seed)
        self.weight = draw_uniform_weights(
            (n_classes, self.rnn.hidden_size), self.rnn.hidden_size, generator
        ).requires_grad_()
        self.bias = torch.zeros(n_classes).requires_grad_()

    def __call__(self, xs: torch.Tensor, labels: torch.Tensor | None = None) -> dict:
        return self.forward(xs, labels)

    def forward(  # pyrefly: ignore[bad-override]
        self, xs: torch.Tensor, labels: torch.Tensor | None = None
    ) -> dict:
        top_hiddens, _ = self.rnn(xs)
        result = {"logits": self.logits_from(top_hiddens[:, -1])}
        if labels is not None:
            result["loss"] = torch.nn.functional.cross_entropy(result["logits"], labels)
        return result

    def collect_parameters(self) -> list:
        return [*self.rnn.collect_parameters(), self.weight, self.bias]

    def to(self, device) -> "SequenceClassifier":
        self.rnn.to(device)
        self.weight = self.weight.to(device).detach().clone().requires_grad_()
        self.bias = self.bias.to(device).detach().clone().requires_grad_()
        return self

    def logits_from(self, last_hidden: torch.Tensor) -> torch.Tensor:
        return last_hidden @ self.weight.T + self.bias
