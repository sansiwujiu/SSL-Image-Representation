"""Headless plots for held-out evaluation and the mask ablation."""

from matplotlib.figure import Figure


def plot_confusion_matrix(matrix, class_names, path):
    figure = Figure(figsize=(8, 7), layout="constrained")
    axis = figure.subplots()
    colors = axis.imshow(matrix, cmap="Blues")
    positions = range(len(class_names))
    axis.set_xticks(positions, class_names, rotation=45, ha="right")
    axis.set_yticks(positions, class_names)
    axis.set(xlabel="Predicted label", ylabel="True label")
    midpoint = matrix.max() / 2
    for true_label, row in enumerate(matrix):
        for predicted_label, count in enumerate(row):
            axis.text(
                predicted_label, true_label, str(count), ha="center", va="center",
                color="white" if count > midpoint else "black",
            )
    figure.colorbar(colors, ax=axis, label="Samples")
    figure.savefig(path, dpi=150)


def plot_mask_ablation(rows, path):
    labels = ("Fixed 25%", "Fixed 40%", "Progressive")
    figure = Figure(figsize=(7, 4), layout="constrained")
    axis = figure.subplots()
    positions = range(len(labels))
    for metric, legend, offset in (("accuracy", "Accuracy", -0.18), ("macro_f1", "Macro-F1", 0.18)):
        bars = axis.bar(
            [position + offset for position in positions],
            [float(row[metric]) for row in rows],
            width=0.34,
            label=legend,
        )
        axis.bar_label(bars, fmt="%.3f", fontsize=9)
    axis.set_xticks(positions, labels)
    axis.set(ylabel="Score", ylim=(0, 1.12))
    axis.legend()
    figure.savefig(path, dpi=150)
