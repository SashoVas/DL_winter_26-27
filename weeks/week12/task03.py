import matplotlib.pyplot as plt

from dl_lib.optim.optimizers import Adam
from dl_lib.recurrent.cells import ElmanCell
from dl_lib.recurrent.classifier import SequenceClassifier
from dl_lib.recurrent.data import (
    make_har_splits,
)
from dl_lib.recurrent.training import train_classifier


def main() -> int:
    splits, _ = make_har_splits()
    train_inputs, _ = splits["train"]
    _, _ = splits["validation"]
    cell = ElmanCell(6, 32, 0)
    classifier = SequenceClassifier(cell, 6, seed=0)
    optimizer = Adam(classifier.collect_parameters(), lr=0.01)
    history = train_classifier(
        classifier,
        optimizer,
        splits["train"],
        steps=300,
        batch_size=64,
        seed=0,
        validation_data=splits["validation"],
        eval_every=25,
    )

    print(f"steps per window: {train_inputs.shape[1]}, optimizer steps: 300")
    print(f"final training loss:   {history['train_loss_at_validation'][-1]}")
    print(f"final validation loss: {history['validation_loss'][-1]}")
    print(f"final validation macro F1: {history['validation_f1'][-1]}")

    _, ax = plt.subplots(figsize=(8, 4))
    ax.plot(
        history["validation_step"],
        history["train_loss_at_validation"],
        marker="o",
        label="training windows",
    )
    ax.plot(
        history["validation_step"],
        history["validation_loss"],
        marker="o",
        label="validation windows",
    )
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("mean cross-entropy")
    ax.set_ylim(0, 2)
    ax.legend()

    plt.show()
    return 0
