import matplotlib.pyplot as plt

from dl_lib.optim.optimizers import Adam
from dl_lib.recurrent.cells import ElmanCell, GruCell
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
    history_first = train_classifier(
        classifier,
        optimizer,
        splits["train"],
        steps=300,
        batch_size=64,
        seed=0,
        validation_data=splits["validation"],
        eval_every=25,
    )
    cell = GruCell(6, 32, 0)
    classifier = SequenceClassifier(cell, 6, seed=0)
    optimizer = Adam(classifier.collect_parameters(), lr=0.01)
    history_second = train_classifier(
        classifier,
        optimizer,
        splits["train"],
        steps=300,
        batch_size=64,
        seed=0,
        validation_data=splits["validation"],
        eval_every=25,
    )

    print(f"128 steps per window, 300 AdamW steps, seed 0")
    print(
        f"elman: final validation loss {history_first['validation_loss'][-1]}, validation macro F1 {history_first['validation_f1'][-1]}%"
    )
    print(
        f"gru: final validation loss {history_second['validation_loss'][-1]}, validation macro F1 {history_second['validation_f1'][-1]}%"
    )

    _, ax = plt.subplots(figsize=(8, 4))
    ax.plot(
        history_first["validation_step"],
        history_first["validation_loss"],
        marker="o",
        label="elman",
    )
    ax.plot(
        history_second["validation_step"],
        history_second["validation_loss"],
        marker="o",
        label="gru",
    )
    ax.set_xlabel("step")
    ax.set_ylabel("validation loss")
    ax.set_ylim(0, 2)
    ax.legend()

    plt.show()
    return 0
