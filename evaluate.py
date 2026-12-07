"""Score a classifier and publish reproducible held-out evaluation results."""

from pathlib import Path

from utils.cli import LINEAR_PROBE_METHODS, make_evaluation_parser


def update_summary(run, scores, train_seconds):
    import csv

    from filelock import FileLock

    from utils.evaluation import atomic_output
    from utils.metrics import SUMMARY_FIELDS, write_csv
    from utils.visualize import plot_mask_ablation

    summary = run.results_dir / "summary.csv"
    summary.parent.mkdir(parents=True, exist_ok=True)
    key_fields = ("method", "seed", "label_ratio", "mask_ratio")
    row = {
        "method": run.method,
        "seed": str(run.seed),
        "label_ratio": str(run.label_ratio),
        "mask_ratio": "" if run.mask_ratio is None else str(run.mask_ratio),
        "accuracy": scores["accuracy"],
        "macro_f1": scores["macro_f1"],
        "train_seconds": train_seconds,
    }
    with FileLock(summary.with_suffix(".csv.lock"), timeout=60):
        previous = []
        if summary.exists():
            with summary.open(encoding="utf-8", newline="") as file:
                previous = list(csv.DictReader(file))
        results = {tuple(record.get(field, "") for field in key_fields): record for record in previous}
        results[tuple(row[field] for field in key_fields)] = row
        with atomic_output(summary) as temporary:
            write_csv(temporary, SUMMARY_FIELDS, (results[key] for key in sorted(results)))

        ablation_budget = run.config["classification"].get("ablation_label_ratio")
        if run.label_ratio == ablation_budget:
            seed, budget = str(run.seed), str(run.label_ratio)
            ablation = [
                results.get(("masked_ae", seed, budget, "0.25")),
                results.get(("masked_ae", seed, budget, "0.4")),
                results.get(("progressive_masked_ae", seed, budget, "")),
            ]
            if all(ablation):
                plot = run.results_dir / "figures" / f"mask_ablation_seed{seed}_labels{budget}.png"
                with atomic_output(plot) as temporary:
                    plot_mask_ablation(ablation, temporary)


def evaluate_classifier(run, split, checkpoint_path=None):
    from torch.utils.data import DataLoader
    from torchvision.datasets import FashionMNIST

    from models.classifier import Classifier
    from utils.evaluation import (
        atomic_output, encode_split, load_checkpoint, load_classification_split, predict, restore_encoder,
    )
    from utils.metrics import classification_metrics, save_predictions
    from utils.visualize import plot_confusion_matrix

    checkpoint_path = checkpoint_path or run.checkpoints_dir / f"{run.name}.pt"
    checkpoint = load_checkpoint(checkpoint_path, run)
    encoder = restore_encoder(run, checkpoint["encoder_state_dict"])
    classifier = Classifier(run.embedding_dim).to(run.device)
    classifier.load_state_dict(checkpoint["classifier_state_dict"])

    dataset = load_classification_split(run, split)
    features = encode_split(encoder, dataset, run)
    loader = DataLoader(features, batch_size=run.batch_size)
    true_labels, predicted_labels, sample_ids = predict(classifier, loader, run.device)
    scores = classification_metrics(true_labels, predicted_labels)

    suffix = f"{run.name}_{split}"
    predictions = run.results_dir / "predictions" / f"{suffix}.csv"
    figure = run.results_dir / "figures" / f"{suffix}_confusion.png"
    with atomic_output(predictions) as temporary:
        save_predictions(temporary, sample_ids, true_labels, predicted_labels)
    with atomic_output(figure) as temporary:
        plot_confusion_matrix(scores["confusion_matrix"], FashionMNIST.classes, temporary)
    if split == "test":
        update_summary(run, scores, checkpoint.get("train_seconds", ""))
    return scores, predictions


def main():
    parser = make_evaluation_parser(
        "Evaluate a trained classifier on a held-out split.", (*LINEAR_PROBE_METHODS, "supervised")
    )
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--checkpoint", type=Path, help="Path to the trained classification model.")
    args = parser.parse_args()

    from utils.evaluation import load_run

    try:
        run = load_run(args)
        scores, predictions = evaluate_classifier(run, args.split, args.checkpoint)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"{args.split}: accuracy={scores['accuracy']:.4f}, macro-F1={scores['macro_f1']:.4f}")
    print(f"Saved {predictions}")


if __name__ == "__main__":
    main()
