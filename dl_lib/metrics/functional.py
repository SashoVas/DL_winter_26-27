import math

import numpy as np
import torch


def apply_threshold(prob: np.ndarray, threshold: float) -> np.ndarray:
    return (prob >= threshold).astype(dtype=int)


def confusion_matrix(true: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "tp": ((pred == 1) & (true == 1)).sum(),
        "tn": ((pred == 0) & (true == 0)).sum(),
        "fp": ((pred == 1) & (true == 0)).sum(),
        "fn": ((pred == 0) & (true == 1)).sum(),
    }


def accuracy(true: np.ndarray, pred: np.ndarray) -> np.float64:
    res = confusion_matrix(true, pred)
    denominator = res["tp"] + res["tn"] + res["fp"] + res["fn"]
    return (
        ((res["tp"] + res["tn"]) / denominator) if denominator != 0 else np.float64(0.0)
    )


def precision(true: np.ndarray, pred: np.ndarray) -> np.float64:
    res = confusion_matrix(true, pred)
    denominator = res["tp"] + res["fp"]
    if denominator == 0:
        return np.float64(0.0)
    return res["tp"] / denominator


def recall(true: np.ndarray, pred: np.ndarray) -> np.float64:
    res = confusion_matrix(true, pred)
    denominator = res["tp"] + res["fn"]
    if denominator == 0:
        return np.float64(0.0)
    return res["tp"] / denominator


def f1_score(true: np.ndarray, pred: np.ndarray) -> np.float64:
    res = confusion_matrix(true, pred)
    denominator = 2 * res["tp"] + res["fp"] + res["fn"]
    if denominator == 0:
        return np.float64(0.0)
    return 2 * res["tp"] / denominator


def pixel_accuracy(target: torch.Tensor, prediction: torch.Tensor) -> float:
    return (target == prediction).float().mean().item()


def iou(target: torch.Tensor, prediction: torch.Tensor, class_index: int) -> float:
    target_class = target == class_index
    prediction_class = prediction == class_index
    intersection = target_class & prediction_class
    union = target_class | prediction_class
    return (intersection.sum() / union.sum()).item()


def mean_iou(target: torch.Tensor, prediction: torch.Tensor, num_classes: int) -> float:
    return (
        (
            sum([iou(target, prediction, class_index=i) for i in range(num_classes)])
            / num_classes
        )
        if num_classes > 0
        else math.nan
    )


def calculate_macro_f1(
    labels: torch.Tensor, predictions: torch.Tensor, num_classes: int
) -> float:
    scores = []
    for c in range(num_classes):
        true_positives = ((predictions == c) & (labels == c)).sum().item()
        predicted = (predictions == c).sum().item()
        actual = (labels == c).sum().item()
        if true_positives == 0:
            scores.append(0.0)
        else:
            precision = true_positives / predicted
            recall = true_positives / actual
            scores.append(2 * precision * recall / (precision + recall))
    return sum(scores) / num_classes
