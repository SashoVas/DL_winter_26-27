import torch

from dl_lib.recurrent.cells import RecurrentCell


def unroll(cell: RecurrentCell, xs: torch.Tensor) -> list[torch.Tensor]:
    state = cell.create_initial_state(xs[:, 0])
    hiddens = []
    for step in range(xs.shape[1]):
        state = cell(xs[:, step], state)
        hiddens.append(cell.extract_hidden(state))
    return hiddens
