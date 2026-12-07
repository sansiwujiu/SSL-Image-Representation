"""Train and validate a linear head on frozen encoder features."""

from pathlib import Path

from utils.cli import LINEAR_PROBE_METHODS, make_evaluation_parser


def train_linear_probe(run, encoder_checkpoint=None):
    from time import perf_counter

    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    from models.classifier import Classifier
    from utils.evaluation import (
        atomic_output, encode_split, load_classification_split, load_frozen_encoder, predict,
    )
    from utils.metrics import classification_metrics, write_csv

    config = run.config["classification"]
    if config["epochs"] < 1:
        raise ValueError("The classification epoch count must be at least one.")
    if config["optimizer"].lower() != "adam":
        raise ValueError("The linear probe currently supports Adam.")
    torch.manual_seed(run.seed)
    train_dataset = load_classification_split(run, "train")
    validation_dataset = load_classification_split(run, "validation")
    encoder = load_frozen_encoder(run, encoder_checkpoint)
    classifier = Classifier(run.embedding_dim).to(run.device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=config["learning_rate"])
    loss_function = nn.CrossEntropyLoss()

    start = perf_counter()
    train_features = encode_split(encoder, train_dataset, run)
    val_features = encode_split(encoder, validation_dataset, run)
    train_loader = DataLoader(
        train_features, batch_size=run.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(run.seed),
    )
    val_loader = DataLoader(val_features, batch_size=run.batch_size)
    history = []
    best_accuracy = -1.0
    for epoch in range(1, config["epochs"] + 1):
        classifier.train()
        total_loss = 0.0
        for features, labels, _ in train_loader:
            optimizer.zero_grad()
            logits = classifier(features.to(run.device))
            loss = loss_function(logits, labels.to(run.device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)

        true_labels, predicted_labels, _ = predict(classifier, val_loader, run.device)
        scores = classification_metrics(true_labels, predicted_labels)
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / len(train_features),
            "val_accuracy": scores["accuracy"],
            "val_macro_f1": scores["macro_f1"],
        })
        if scores["accuracy"] > best_accuracy:
            best_accuracy = scores["accuracy"]
            best_epoch = epoch
            best_classifier = {
                name: tensor.detach().cpu().clone() for name, tensor in classifier.state_dict().items()
            }

    checkpoint = run.checkpoints_dir / f"{run.name}.pt"
    log = run.results_dir / "logs" / f"{run.name}.csv"
    train_seconds = perf_counter() - start
    with atomic_output(log) as temporary:
        write_csv(temporary, ("epoch", "train_loss", "val_accuracy", "val_macro_f1"), history)
    with atomic_output(checkpoint) as temporary:
        torch.save({
            "encoder_state_dict": {name: value.cpu() for name, value in encoder.state_dict().items()},
            "classifier_state_dict": best_classifier,
            "method": run.method,
            "mask_ratio": run.mask_ratio,
            "seed": run.seed,
            "label_ratio": run.label_ratio,
            "epoch": best_epoch,
            "train_seconds": train_seconds,
            "config": run.config,
        }, temporary)
    return checkpoint, history[best_epoch - 1]


def main():
    parser = make_evaluation_parser(
        "Train a linear classification head on frozen encoder features.", LINEAR_PROBE_METHODS
    )
    parser.add_argument("--encoder-checkpoint", type=Path, help="Path to the pretrained encoder.")
    args = parser.parse_args()

    from utils.evaluation import load_run

    try:
        run = load_run(args)
        checkpoint, best = train_linear_probe(run, args.encoder_checkpoint)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Epoch {best['epoch']}: val accuracy={best['val_accuracy']:.4f}, "
          f"val macro-F1={best['val_macro_f1']:.4f}")
    print(f"Saved {checkpoint}")


if __name__ == "__main__":
    main()
