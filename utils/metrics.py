"""Classification metrics and result tables."""

import csv
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


SUMMARY_FIELDS = ("method", "seed", "label_ratio", "mask_ratio", "accuracy", "macro_f1", "train_seconds")


def classification_metrics(true_labels, predicted_labels, num_classes=10):
    """Use the same class set for Macro-F1 and the confusion matrix."""
    classes = list(range(num_classes))
    return {
        "accuracy": accuracy_score(true_labels, predicted_labels),
        "macro_f1": f1_score(
            true_labels, predicted_labels, labels=classes, average="macro", zero_division=0
        ),
        "confusion_matrix": confusion_matrix(true_labels, predicted_labels, labels=classes),
    }


def write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_predictions(path, sample_ids, true_labels, predicted_labels):
    fields = ("sample_id", "true_label", "pred_label")
    rows = (
        dict(zip(fields, (sample_id, true_label, predicted_label)))
        for sample_id, true_label, predicted_label in zip(
            sample_ids, true_labels, predicted_labels, strict=True
        )
    )
    write_csv(path, fields, rows)
