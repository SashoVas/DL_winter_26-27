from collections.abc import Iterator
from typing import TypedDict

import torch

from dl_lib.metrics.functional import calculate_macro_f1
from dl_lib.recurrent.classifier import SequenceClassifier


class TrainingHistory(TypedDict):
    loss: list[float]
    validation_step: list[int]
    train_loss_at_validation: list[float]
    validation_loss: list[float]
    validation_f1: list[float]


def predict_classes(classifier: SequenceClassifier, xs: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return torch.argmax(classifier(xs)["logits"], dim=-1)


def iterate_batches(
    inputs: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    generator: torch.Generator,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    while True:
        order = torch.randperm(len(inputs), generator=generator)
        for start in range(0, len(inputs) - batch_size + 1, batch_size):
            indices = order[start : start + batch_size]
            yield inputs[indices], labels[indices]


def _evaluate(
    classifier: SequenceClassifier, split: tuple[torch.Tensor, torch.Tensor]
) -> tuple[float, float]:
    inputs, labels = split
    with torch.no_grad():
        output = classifier(inputs, labels)
    predictions = torch.argmax(output["logits"], dim=-1)
    loss = output["loss"].item()
    return loss, calculate_macro_f1(labels, predictions, classifier.n_classes)


from dl_lib.optim.optimizer import Optimizer


def train_classifier(
    classifier: SequenceClassifier,
    optimizer: Optimizer,
    train_data: tuple[torch.Tensor, torch.Tensor],
    steps: int,
    batch_size: int = 64,
    seed: int = 0,
    validation_data: tuple[torch.Tensor, torch.Tensor] | None = None,
    eval_every: int = 0,
) -> TrainingHistory:
    history: TrainingHistory = {
        "loss": [],
        "validation_step": [],
        "train_loss_at_validation": [],
        "validation_loss": [],
        "validation_f1": [],
    }
    generator = torch.Generator().manual_seed(seed)
    batches = iterate_batches(*train_data, batch_size, generator)

    for step in range(1, steps + 1):
        xs, ys = next(batches)
        optimizer.zero_grad()
        loss = classifier(xs, ys)["loss"]
        loss.backward()
        optimizer.step()
        history["loss"].append(loss.item())

        if validation_data is not None and eval_every > 0 and step % eval_every == 0:
            train_loss, _ = _evaluate(classifier, train_data)
            validation_loss, validation_f1 = _evaluate(classifier, validation_data)
            history["validation_step"].append(step)
            history["train_loss_at_validation"].append(train_loss)
            history["validation_loss"].append(validation_loss)
            history["validation_f1"].append(validation_f1)

    return history
