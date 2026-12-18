import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from dl_lib.optim.optimizers import AdamW
from dl_lib.recurrent.cells import GruCell, LstmCell, RecurrentCell
from dl_lib.recurrent.classifier import SequenceClassifier
from dl_lib.recurrent.data import (
    N_CLASSES,
    make_har_splits,
    calculate_majority_class_macro_f1,
)
from dl_lib.recurrent.training import _evaluate, train_classifier
import torch

SEED = 0
EVAL_EVERY = 25
OUTPUT = Path("results/week12/task07")


@dataclass
class ModelConfig:
    make_cell: Callable[[int, int], RecurrentCell]
    layers: int = 1
    hidden_size: int = 32
    lr: float = 0.005
    steps: int = 300
    batch_size: int = 64


MODELS: dict[str, ModelConfig] = {
    "gru_3_layer": ModelConfig(
        lambda i, h: GruCell(i, h, SEED), layers=3, steps=201, hidden_size=64
    ),
}


def build_classifier(config: ModelConfig, n_features: int) -> SequenceClassifier:
    sizes = [n_features] + [config.hidden_size] * (config.layers - 1)
    cells = [config.make_cell(size, config.hidden_size) for size in sizes]
    return SequenceClassifier(cells[0], N_CLASSES, seed=SEED, upper_cells=cells[1:])


def main() -> int:
    splits, _ = make_har_splits()
    n_features = splits["train"][0].shape[2]

    # device = "cuda" if torch.cuda.is_available() else "xpu"
    rows = []
    for name, config in MODELS.items():
        classifier = build_classifier(config, n_features)
        # classifier.to(device)
        optimizer = AdamW(classifier.collect_parameters(), lr=config.lr)
        history = train_classifier(
            classifier,
            optimizer,
            splits["train"],
            steps=config.steps,
            batch_size=config.batch_size,
            seed=SEED,
            validation_data=splits["validation"],
            eval_every=EVAL_EVERY,
        )
        _, test_f1 = _evaluate(classifier, splits["test"])
        rows.append(
            {
                "model": name,
                "layers": config.layers,
                "hidden_size": config.hidden_size,
                "lr": config.lr,
                "steps": config.steps,
                "batch_size": config.batch_size,
                "validation_steps": history["validation_step"],
                "train_losses": history["train_loss_at_validation"],
                "validation_losses": history["validation_loss"],
                "validation_f1s": history["validation_f1"],
                "best_validation_f1": max(history["validation_f1"]),
                "test_f1": test_f1,
            }
        )
        print(f"{name}: validation macro F1 {history['validation_f1'][-1]:.4f}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / "results_best_model.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return 0
