import matplotlib.pyplot as plt
import torch

from dl_lib.recurrent.cells import ElmanCell
from dl_lib.recurrent.data import make_har_splits
from dl_lib.recurrent.functional import unroll

ACTIVITIES = {"walking": 0, "sitting": 3, "laying": 5}


def main() -> int:
    splits, _ = make_har_splits()
    inputs, labels = splits["train"]
    indices = [
        torch.where(labels == activity)[0][0].item() for activity in ACTIVITIES.values()
    ]
    windows = inputs[indices]

    cell = ElmanCell(inputs.shape[2], 32, seed=0)
    with torch.no_grad():
        hiddens = unroll(cell, windows)

    print(f"hidden states: {len(hiddens)}, each of shape {tuple(hiddens[0].shape)}")

    states = torch.stack(hiddens, dim=1)
    _, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, name, state in zip(axes, ACTIVITIES, states):
        ax.imshow(state.T, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        ax.set_title(name)
        ax.set_xlabel("step")
    axes[0].set_ylabel("hidden unit")
    plt.show()
    return 0
