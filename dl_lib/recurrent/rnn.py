from dl_lib.nn.module import Module
from dl_lib.recurrent.cells import RecurrentCell
from dl_lib.recurrent.functional import unroll
import torch


class RNN(Module):
    def __init__(self, cells: list[RecurrentCell]):
        super().__init__()
        self.cells = cells
        self.hidden_size = cells[-1].hidden_size

    def __call__(self, xs: torch.Tensor) -> tuple[torch.Tensor, list]:
        return self.forward(xs)

    def forward(  # pyrefly: ignore[bad-override]
        self, xs: torch.Tensor
    ) -> tuple[torch.Tensor, list]:
        final_states = []
        for cell in self.cells:
            state = cell.create_initial_state(xs[:, 0])
            hiddens = []
            for step in range(xs.shape[1]):
                state = cell(xs[:, step], state)
                hiddens.append(cell.extract_hidden(state))
            xs = torch.stack(hiddens, dim=1)
            final_states.append(state)
        return xs, final_states

    def collect_parameters(self) -> list[torch.Tensor]:
        return [weight for cell in self.cells for weight in cell.collect_parameters()]

    def to(self, device) -> Module:
        for cell in self.cells:
            cell.to(device)
        return self
