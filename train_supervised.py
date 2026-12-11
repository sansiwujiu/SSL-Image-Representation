"""End-to-end supervised baseline on the shared encoder, maintained by member 1.

Purpose: the labelled-only reference point every self-supervised method is
compared against. The same ``Encoder`` used by AE / rotation is trained jointly
with the ten-way linear head owned by member 4, so any gap in accuracy comes
from the representation rather than from a different architecture.

Everything is driven by ``configs/default.json`` plus CLI overrides, and both
label ratios can be run in one command so the 1% and 10% results stay comparable.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from models.classifier import Classifier
from models.encoder import Encoder
from utils.cli import make_parser
from utils.dataset import build_classification_loader, load_config, resolve_path
from utils.logging_utils import build_logger, log_metrics, log_run_header
from utils.metrics import SUMMARY_FIELDS, classification_metrics, save_predictions, write_csv
from utils.seed import read_seed, set_global_seed

METHOD = "supervised"


class SupervisedCNN(nn.Module):
    """The shared encoder plus a ten-way classifier head, trained end to end."""

    def __init__(self, embedding_dim: int = 128, num_classes: int = 10) -> None:
        super().__init__()
        self.encoder = Encoder(embedding_dim=embedding_dim)
        self.classifier = Classifier(embedding_dim=embedding_dim, num_classes=num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Map ``[B, 1, 28, 28]`` images to ``[B, num_classes]`` logits (no softmax)."""
        return self.classifier(self.encoder(images))


def build_parser() -> argparse.ArgumentParser:
    """Build the supervised-baseline parser; defaults all come from the config."""
    parser = make_parser("Train the supervised CNN baseline end to end.")
    parser.add_argument(
        "--label-ratio",
        type=float,
        nargs="+",
        help="Labeled training fraction(s); default: every ratio listed in the config.",
    )
    parser.add_argument("--seed", type=int, help="Override the seed from the config.")
    parser.add_argument("--epochs", type=int, help="Override classification.epochs.")
    parser.add_argument("--batch-size", type=int, help="Override classification.batch_size.")
    parser.add_argument("--lr", type=float, help="Override classification.learning_rate.")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Default: auto-detect.")
    parser.add_argument("--split-file", type=Path, help="Override the shared split JSON path.")
    parser.add_argument("--log-dir", type=str, default="results/logs", help="Where run logs are written.")
    return parser


def resolve_settings(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    """Merge CLI overrides on top of ``config["classification"]``."""
    classification = config.get("classification", {})
    ratios = args.label_ratio if args.label_ratio else list(config["data"]["label_ratios"])
    known = set(float(ratio) for ratio in config["data"]["label_ratios"])
    for ratio in ratios:
        if float(ratio) not in known:
            raise ValueError(f"label ratio {ratio} is not listed in the config: {sorted(known)}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment; use --device cpu.")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    return {
        "seed": read_seed(config, args.seed),
        "label_ratios": [float(ratio) for ratio in ratios],
        "epochs": args.epochs if args.epochs is not None else classification.get("epochs", 10),
        "batch_size": args.batch_size if args.batch_size is not None else classification.get("batch_size", 128),
        "lr": args.lr if args.lr is not None else classification.get("learning_rate", 1e-3),
        "optimizer": classification.get("optimizer", "adam"),
        "patience": int(classification.get("patience", 0)),
        "device": device,
        "split_file": args.split_file,
        "embedding_dim": config.get("model", {}).get("embedding_dim", 128),
        "num_classes": config.get("data", {}).get("num_classes", 10),
    }


def train_one_epoch(
    model: SupervisedCNN,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run one supervised pass and return the mean cross-entropy loss."""
    model.train()
    total_loss, total_samples = 0.0, 0
    for images, labels, _sample_ids in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)  # logits go straight into cross-entropy
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)
    return total_loss / max(total_samples, 1)


@torch.no_grad()
def collect_predictions(
    model: SupervisedCNN,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int], list[int]]:
    """Return ``(sample_ids, true_labels, predicted_labels)`` for one split."""
    model.eval()
    sample_ids: list[int] = []
    true_labels: list[int] = []
    predicted: list[int] = []
    for images, labels, indices in loader:
        logits = model(images.to(device))
        predicted.extend(logits.argmax(dim=1).cpu().tolist())
        true_labels.extend(labels.tolist())
        sample_ids.extend(indices.tolist())
    return sample_ids, true_labels, predicted


def save_checkpoint(
    path: Path,
    model: SupervisedCNN,
    config: dict[str, Any],
    seed: int,
    label_ratio: float,
    epochs: int,
    train_seconds: float,
) -> Path:
    """Store the joint weights plus the fields the shared loader contract expects."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder_state_dict": model.encoder.state_dict(),
            "classifier_state_dict": model.classifier.state_dict(),
            "method": METHOD,
            "seed": seed,
            "label_ratio": label_ratio,
            "mask_ratio": None,
            "epoch": epochs,
            "train_seconds": round(train_seconds, 3),
            "config": config,
        },
        path,
    )
    return path


def run_one_ratio(
    config: dict[str, Any],
    settings: dict[str, Any],
    label_ratio: float,
    logger: Any,
) -> dict[str, Any]:
    """Train and evaluate the baseline for a single label ratio, returning one summary row."""
    device = torch.device(settings["device"])
    seed = settings["seed"]
    name = f"{METHOD}_seed{seed}_labels{label_ratio}"

    train_loader = build_classification_loader(
        config, label_ratio=label_ratio, split="train",
        batch_size=settings["batch_size"], seed=seed, split_file=settings["split_file"],
    )
    validation_loader = build_classification_loader(
        config, split="validation", batch_size=settings["batch_size"],
        seed=seed, split_file=settings["split_file"],
    )
    test_loader = build_classification_loader(
        config, split="test", batch_size=settings["batch_size"],
        seed=seed, split_file=settings["split_file"],
    )

    model = SupervisedCNN(settings["embedding_dim"], settings["num_classes"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    logger.info("%s: %d labeled images, %d batches per epoch",
                name, len(train_loader.dataset), len(train_loader))

    started = time.perf_counter()
    best_val_accuracy = 0.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    patience = int(settings.get("patience", 0))
    for epoch in range(1, settings["epochs"] + 1):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        _ids, true_labels, predicted = collect_predictions(model, validation_loader, device)
        metrics = classification_metrics(true_labels, predicted, settings["num_classes"])
        log_metrics(logger, f"epoch {epoch}", {"loss": loss, "val_acc": metrics["accuracy"],
                                              "val_f1": metrics["macro_f1"]})
        # Keep the weights that reach the highest validation accuracy, matching
        # the linear-probe protocol, so the baseline is not scored on a later,
        # overfitted epoch.
        if metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = metrics["accuracy"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if patience and stale_epochs >= patience:
                logger.info("early stop at epoch %d, best epoch %d", epoch, best_epoch)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    train_seconds = time.perf_counter() - started

    # Test predictions are the deliverable: one row per official test image.
    sample_ids, true_labels, predicted = collect_predictions(model, test_loader, device)
    test_metrics = classification_metrics(true_labels, predicted, settings["num_classes"])
    predictions_dir = resolve_path(config["outputs"]["results_dir"]) / "predictions"
    save_predictions(predictions_dir / f"{name}_test.csv", sample_ids, true_labels, predicted)

    # Validation predictions are kept too, so the report can show both splits.
    sample_ids, true_labels, predicted = collect_predictions(model, validation_loader, device)
    val_metrics = classification_metrics(true_labels, predicted, settings["num_classes"])
    save_predictions(predictions_dir / f"{name}_validation.csv", sample_ids, true_labels, predicted)

    checkpoints_dir = resolve_path(config["outputs"]["checkpoints_dir"])
    save_checkpoint(checkpoints_dir / f"{name}.pt", model, config, seed, label_ratio,
                    best_epoch or settings["epochs"], train_seconds)
    # Encoder-only file, so another script can reuse this representation like a pretrained one.
    torch.save(model.encoder.state_dict(), checkpoints_dir / f"{name}_encoder.pt")

    row = {
        "method": METHOD,
        "seed": seed,
        "label_ratio": label_ratio,
        "mask_ratio": "",
        "accuracy": round(float(test_metrics["accuracy"]), 4),
        "macro_f1": round(float(test_metrics["macro_f1"]), 4),
        "train_seconds": round(float(train_seconds), 2),
    }
    detail = {
        **row,
        "epochs": best_epoch or settings["epochs"],
        "max_epochs": settings["epochs"],
        "batch_size": settings["batch_size"],
        "lr": settings["lr"],
        "optimizer": settings["optimizer"],
        "device": settings["device"],
        "best_val_accuracy": round(float(best_val_accuracy), 4),
        "val_accuracy": round(float(val_metrics["accuracy"]), 4),
        "val_macro_f1": round(float(val_metrics["macro_f1"]), 4),
        "checkpoint": str(Path(checkpoints_dir / f"{name}.pt").relative_to(resolve_path("."))).replace("\\", "/"),
    }
    detail_path = resolve_path(config["outputs"]["results_dir"]) / "supervised" / f"{name}.json"
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    detail_path.write_text(json.dumps(detail, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    log_metrics(logger, "test", {"accuracy": test_metrics["accuracy"],
                                 "macro_f1": test_metrics["macro_f1"],
                                 "seconds": train_seconds})
    return row


def write_summary(config: dict[str, Any], rows: Sequence[dict[str, Any]]) -> Path:
    """Append or update the supervised summary table keyed by seed and label ratio."""
    path = resolve_path(config["outputs"]["results_dir"]) / "summary_supervised.csv"
    existing: list[dict[str, Any]] = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as file:
            existing = list(csv.DictReader(file))
    kept = [row for row in existing if not _same_run(row, rows)]
    write_csv(path, SUMMARY_FIELDS, [*kept, *rows])
    return path


def _same_run(existing: dict[str, Any], rows: Sequence[dict[str, Any]]) -> bool:
    """True when the existing row describes one of the runs just produced."""
    for row in rows:
        if (str(existing.get("method")) == str(row["method"])
                and str(existing.get("seed")) == str(row["seed"])
                and _ratio_equal(existing.get("label_ratio"), row["label_ratio"])):
            return True
    return False


def _ratio_equal(left: Any, right: float) -> bool:
    """Compare a CSV cell to a ratio tolerantly ("0.01" vs 0.01)."""
    try:
        return abs(float(left) - float(right)) < 1e-9
    except (TypeError, ValueError):
        return False


def main(argv: Sequence[str] | None = None) -> int:
    """Run the baseline for every requested label ratio and write the tables."""
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_config(args.config)
    settings = resolve_settings(args, config)
    seed = set_global_seed(settings["seed"])

    logger = build_logger(f"{METHOD}_seed{seed}", log_dir=args.log_dir)
    log_run_header(logger, method=METHOD, seed=seed, ratios=settings["label_ratios"],
                   epochs=settings["epochs"], device=settings["device"])

    rows = [run_one_ratio(config, settings, ratio, logger) for ratio in settings["label_ratios"]]
    summary_path = write_summary(config, rows)
    logger.info("summary written to %s", summary_path.relative_to(resolve_path(".")).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
