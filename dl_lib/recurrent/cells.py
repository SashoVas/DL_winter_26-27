from abc import abstractmethod
from typing import Any

import torch

from dl_lib.nn.module import Module

WEIGHT_NAMES = ("weight_ih", "weight_hh", "bias_ih", "bias_hh")


def draw_uniform_weights(
    shape: tuple[int, ...], hidden_size: int, generator: torch.Generator
) -> torch.Tensor:
    return (
        torch.rand(
            shape,
            generator=generator,
        )
        * 2
        - 1
    ) / hidden_size**0.5


class RecurrentCell(Module):
    n_gates = 1

    def __init__(self, input_size: int, hidden_size: int, seed: int):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.hidden_size = hidden_size
        self.weight_ih = draw_uniform_weights(
            (self.n_gates * hidden_size, input_size), hidden_size, generator=generator
        ).requires_grad_()
        self.weight_hh = draw_uniform_weights(
            (self.n_gates * hidden_size, hidden_size), hidden_size, generator=generator
        ).requires_grad_()
        self.bias_ih = draw_uniform_weights(
            (self.n_gates * hidden_size,), hidden_size, generator=generator
        ).requires_grad_()
        self.bias_hh = draw_uniform_weights(
            (self.n_gates * hidden_size,), hidden_size, generator=generator
        ).requires_grad_()

    def collect_parameters(self) -> list:
        return [self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh]

    def _make_trainable(self) -> None:
        self.weight_ih = self.weight_ih.detach().clone().requires_grad_()
        self.weight_hh = self.weight_hh.detach().clone().requires_grad_()
        self.bias_ih = self.bias_ih.detach().clone().requires_grad_()
        self.bias_hh = self.bias_hh.detach().clone().requires_grad_()

    def to(self, device) -> "RecurrentCell":
        self.weight_ih = self.weight_ih.to(device)
        self.weight_hh = self.weight_hh.to(device)
        self.bias_ih = self.bias_ih.to(device)
        self.bias_hh = self.bias_hh.to(device)
        self._make_trainable()
        return self

    def __call__(self, step_input: torch.Tensor, state: Any = None) -> Any:
        return self.forward(step_input, state)

    def _project(
        self, x: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            x @ self.weight_ih.T + self.bias_ih,
            hidden @ self.weight_hh.T + self.bias_hh,
        )

    def _zeros(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            (x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device
        )

    @abstractmethod
    def create_initial_state(self, x: torch.Tensor) -> Any:
        pass

    @abstractmethod
    def extract_hidden(self, state: Any) -> torch.Tensor:
        pass

    @abstractmethod
    def forward(self, x: torch.Tensor, state: Any = None) -> Any:
        pass


class HiddenStateCell(RecurrentCell):
    def create_initial_state(self, x: torch.Tensor) -> torch.Tensor:
        return self._zeros(x)

    def extract_hidden(self, state: torch.Tensor) -> torch.Tensor:
        return state


class ElmanCell(HiddenStateCell):
    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> torch.Tensor:
        if state is None:
            state = self.create_initial_state(x)

        input, hidden = self._project(x, state)
        return torch.tanh(input + hidden)


class GruCell(HiddenStateCell):
    n_gates = 3

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> torch.Tensor:
        if state is None:
            state = self.create_initial_state(x)

        projected_input, projected_hidden = self._project(x, state)
        input_reset, input_update, input_new = projected_input.chunk(3, dim=-1)
        hidden_reset, hidden_update, hidden_new = projected_hidden.chunk(3, dim=-1)

        reset = torch.sigmoid(input_reset + hidden_reset)
        update = torch.sigmoid(input_update + hidden_update)
        candidate = torch.tanh(input_new + reset * hidden_new)
        return (1 - update) * candidate + update * state


class LstmCell(RecurrentCell):
    n_gates = 4

    def __init__(
        self, input_size: int, hidden_size: int, seed: int, forget_bias: float = 0.0
    ):
        super().__init__(input_size, hidden_size, seed)
        with torch.no_grad():
            self.bias_ih[hidden_size : 2 * hidden_size] = forget_bias

    def create_initial_state(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._zeros(x), self._zeros(x)

    def extract_hidden(self, state: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return state[0]

    def _split_gates(
        self, x: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        projected_input, projected_hidden = self._project(x, hidden)
        input_gate, forget_gate, candidate, output_gate = (
            projected_input + projected_hidden
        ).chunk(4, dim=-1)
        return input_gate, forget_gate, candidate, output_gate

    def forward(
        self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if state is None:
            state = self.create_initial_state(x)

        hidden, cell_state = state
        input_gate, forget_gate, candidate, output_gate = self._split_gates(x, hidden)

        new_cell_state = torch.sigmoid(forget_gate) * cell_state + torch.sigmoid(
            input_gate
        ) * torch.tanh(candidate)
        new_hidden = torch.sigmoid(output_gate) * torch.tanh(new_cell_state)
        return new_hidden, new_cell_state
