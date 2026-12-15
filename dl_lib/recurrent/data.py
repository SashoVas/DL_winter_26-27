import torch

CHANNELS = (
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
)
N_CLASSES = 6


def load_group(root: str, split: str) -> tuple:

    with open(f"{root}/{split}/subject_{split}.txt") as file:
        subject_lines = [int(line.rstrip()) for line in file]

    with open(f"{root}/{split}/y_{split}.txt") as file:
        y_lines = [int(line.rstrip()) for line in file]
    data_columns = []
    for channel in CHANNELS:
        with open(f"{root}/{split}/signals/{channel}_{split}.txt") as file:
            data_columns.append([[float(v) for v in line.split()] for line in file])

    data = torch.tensor(data_columns).permute(1, 2, 0)
    y = torch.tensor(y_lines) - 1
    windows = torch.tensor(subject_lines)

    return data, y, windows


def split_subjects(subjects: torch.Tensor, n_validation: int, seed: int) -> tuple:

    ids = sorted(set(subjects.tolist()))
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(ids), generator=generator).tolist()
    validation_ids = sorted(ids[i] for i in order[:n_validation])
    train_ids = sorted(ids[i] for i in order[n_validation:])
    return train_ids, validation_ids


def _standardize(
    inputs: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    return (inputs - mean) / std


def make_har_splits(
    root: str = "DATA/uci_har", seed: int = 0, n_validation_subjects: int = 5
) -> tuple:
    train_inputs, train_labels, train_subjects = load_group(root, "train")
    test_inputs, test_labels, test_subjects = load_group(root, "test")

    train_ids, validation_ids = split_subjects(
        train_subjects, n_validation_subjects, seed
    )
    validation_mask = torch.isin(train_subjects, torch.tensor(validation_ids))

    x_train = train_inputs[~validation_mask]
    x_validation = train_inputs[validation_mask]
    mean = x_train.mean(dim=(0, 1))
    std = x_train.std(dim=(0, 1))

    splits = {
        "train": (_standardize(x_train, mean, std), train_labels[~validation_mask]),
        "validation": (
            _standardize(x_validation, mean, std),
            train_labels[validation_mask],
        ),
        "test": (_standardize(test_inputs, mean, std), test_labels),
    }
    subjects = {
        "train": train_ids,
        "validation": validation_ids,
        "test": sorted(set(test_subjects.tolist())),
    }
    return splits, subjects


def calculate_majority_class_macro_f1(
    train_labels: torch.Tensor, labels: torch.Tensor, n_classes: int = N_CLASSES
) -> float:
    majority = int(torch.bincount(train_labels, minlength=n_classes).argmax())
    predictions = torch.full_like(labels, majority)
    scores = []
    for c in range(n_classes):
        true_positives = ((predictions == c) & (labels == c)).sum().item()
        predicted = (predictions == c).sum().item()
        actual = (labels == c).sum().item()
        if true_positives == 0:
            scores.append(0.0)
        else:
            precision = true_positives / predicted
            recall = true_positives / actual
            scores.append(2 * precision * recall / (precision + recall))
    return sum(scores) / n_classes
