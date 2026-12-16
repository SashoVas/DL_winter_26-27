import torch

from dl_lib.recurrent.data import (
    N_CLASSES,
    calculate_majority_class_macro_f1,
    make_har_splits,
)


def main() -> int:
    splits, subjects = make_har_splits()

    for split, (data, y) in splits.items():
        print(
            f"{split}: {len(subjects[split])} participants, windows {tuple(data.shape)}, per activity {torch.bincount(y, minlength=N_CLASSES).tolist()}"
        )

    print("majority-class baseline:")
    print(
        f"  validation macro F1: {calculate_majority_class_macro_f1(splits['train'][1], splits['validation'][1]) * 100}%"
    )
    print(
        f"        test macro F1: {calculate_majority_class_macro_f1(splits['train'][1], splits['test'][1]) * 100}%"
    )
    return 0
