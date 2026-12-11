"""Mask schedule for zero-based pretraining epochs."""


def mask_ratio(epoch, total_epochs, config):
    """Interpolate both endpoints. A one-epoch smoke test uses the start ratio."""
    if total_epochs < 1 or not 0 <= epoch < total_epochs:
        raise ValueError("Expected 0 <= epoch < total_epochs.")
    start = config["start_ratio"]
    end = config["end_ratio"]
    if not 0 < start <= end <= 1:
        raise ValueError("Expected 0 < start_ratio <= end_ratio <= 1.")
    if total_epochs == 1:
        return start
    if epoch == total_epochs - 1:
        return end
    return start + (end - start) * epoch / (total_epochs - 1)


def plot_schedule(history, path):
    """Plot the requested and measured ratios from one training run."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    epochs = [row["epoch"] for row in history]
    ax.plot(epochs, [r["target_mask_ratio"] for r in history],
            "--", color="#d76729", label="Training target", zorder=3)
    ax.plot(epochs, [r["train_mask_ratio"] for r in history],
            "o-", color="#17618d", label="Training actual")
    ax.plot(epochs, [r["validation_mask_ratio"] for r in history],
            "s:", color="#15775d", label="Validation actual")
    ax.set(xlabel="Epoch", ylabel="Masked fraction", xticks=epochs, ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left")
    fig.savefig(path, dpi=180)
