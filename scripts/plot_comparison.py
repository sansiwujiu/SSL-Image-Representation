"""Regenerate the test-set comparison bar chart from results/summary.csv.

The repository keeps the published figure at
``results/figures/classification_comparison_seed42.png``; this script rebuilds
it from the authoritative summary table so the picture can never drift away
from the measured numbers.

Usage::

    python scripts/plot_comparison.py            # default paths
    python scripts/plot_comparison.py --help
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Display order and labels; the first seven entries are the main table.
METHOD_ORDER = [
    ("random", "", "Random"),
    ("ae", "", "AE"),
    ("dae", "", "DAE"),
    ("masked_ae", "0.25", "Masked 25%"),
    ("masked_ae", "0.4", "Masked 40%"),
    ("progressive_masked_ae", "", "Progressive"),
    ("rotation", "", "Rotation"),
    ("supervised", "", "Supervised"),
]
BUDGETS = ("0.01", "0.1")


def load_rows(path: Path) -> dict[tuple[str, str, str], dict[str, float]]:
    """Index summary.csv by (method, mask_ratio, label_ratio)."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = {}
        for record in csv.DictReader(handle):
            key = (record["method"], record.get("mask_ratio", ""), record["label_ratio"])
            rows[key] = {
                "accuracy": float(record["accuracy"]),
                "macro_f1": float(record["macro_f1"]),
            }
        return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "results/summary.csv")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results/figures/classification_comparison_seed42.png",
    )
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows = load_rows(args.summary)
    labels = [label for _, _, label in METHOD_ORDER]
    positions = np.arange(len(labels))
    width = 0.38
    colors = {"0.01": "#4C72B0", "0.1": "#DD8452"}

    figure, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    for axis, metric, title in zip(axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro-F1")):
        for offset, budget in zip((-width / 2, width / 2), BUDGETS):
            values = []
            for method, mask, _ in METHOD_ORDER:
                record = rows.get((method, mask, budget))
                values.append(record[metric] if record else float("nan"))
            bars = axis.bar(positions + offset, values, width,
                            label=f"{float(budget):.0%} labels", color=colors[budget],
                            edgecolor="white", linewidth=0.6)
            for bar, value in zip(bars, values):
                if np.isnan(value):
                    continue
                axis.text(bar.get_x() + bar.get_width() / 2, value + 0.008,
                          f"{value:.3f}", ha="center", va="bottom", fontsize=7.5)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
        axis.set_ylabel(title)
        axis.set_ylim(0, 1.0)
        axis.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.7)
        axis.set_axisbelow(True)
        axis.set_title(title, fontsize=11)
        axis.legend(loc="lower right", fontsize=9, frameon=False)

    figure.suptitle("Fashion-MNIST test set, seed 42", fontsize=12)
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=200)
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
