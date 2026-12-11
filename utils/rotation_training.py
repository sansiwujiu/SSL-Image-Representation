"""Train the rotation task and export the final encoder for linear evaluation."""

import copy
import json
import math
import platform
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from models.encoder import Encoder
from models.rotation import RotationHead, rotate_batch
from utils.dataset import (
    IndexedImageDataset, build_pretrain_loader, load_fashion_mnist,
    load_split_manifest, resolve_path, resolve_split_path,
)
from utils.evaluation import atomic_output
from utils.logging_utils import log_metrics
from utils.metrics import write_csv
from utils.reconstruction_training import portable_path
from utils.seed import make_generator


def run_epoch(model, loader, generator, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    with torch.set_grad_enabled(training):
        for images in loader:
            inputs, targets = rotate_batch(images.to(device), generator)
            logits = model(inputs)
            loss = nn.functional.cross_entropy(logits, targets)
            if not math.isfinite(loss.item()):
                raise ValueError("Non-finite rotation loss")
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(images)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            count += len(images)
    if not count:
        raise ValueError("Empty rotation data split")
    return total_loss / count, correct / count


def run_pretrain(config, settings, logger):
    config = copy.deepcopy(config)
    seed = settings["seed"]
    config["seeds"] = [seed]
    params = config["pretrain"]
    epochs, batch_size, lr = settings["epochs"], settings["batch_size"], settings["lr"]
    if min(epochs, batch_size, lr) <= 0 or not math.isfinite(lr):
        raise ValueError("Expected positive epochs, batch size and learning rate")
    if params["optimizer"].lower() != "adam":
        raise ValueError("Only Adam is supported")
    validation_seed = seed + 200
    params.update(epochs=epochs, batch_size=batch_size, learning_rate=lr,
                  checkpoint_selection="last_epoch",
                  rotation=dict(train_seed=seed, validation_seed=validation_seed,
                                counterclockwise_degrees=[0, 90, 180, 270]))
    device = torch.device(settings["device"] or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(min(4, torch.get_num_threads()))
    split_path = resolve_split_path(config, settings["split_file"])
    split = load_split_manifest(split_path)
    if set(split["train_indices"]) & set(split["validation_indices"]):
        raise ValueError("Training and validation overlap")
    train = build_pretrain_loader(config, seed=seed, split_file=split_path)
    validation = DataLoader(
        IndexedImageDataset(load_fashion_mnist(config, True), split["validation_indices"]),
        batch_size=batch_size,
    )
    dim = settings["embedding_dim"]
    encoder = Encoder(dim)
    head = RotationHead(dim)
    model = nn.Sequential(encoder, head).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = make_generator(seed)
    name = f"rotation_seed{seed}"
    output = resolve_path(config["outputs"]["results_dir"]) / "pretrain" / name
    checkpoint = resolve_path(config["outputs"]["checkpoints_dir"]) / f"{name}_encoder.pt"
    history = []
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train, generator, device, optimizer)
        # Regenerate the same validation angles at every epoch.
        val_loss, val_acc = run_epoch(model, validation, make_generator(validation_seed), device)
        row = dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc,
                   validation_loss=val_loss, validation_accuracy=val_acc,
                   elapsed_seconds=perf_counter() - start)
        history.append(row)
        log_metrics(logger, f"rotation {epoch}/{epochs}", row)
        with atomic_output(output / "history.csv") as tmp:
            write_csv(tmp, list(row), history)

    elapsed = perf_counter() - start
    best = min(history, key=lambda record: record["validation_loss"])
    state = dict(encoder_state_dict=encoder.state_dict(), rotation_head_state_dict=head.state_dict(),
                 method="rotation", seed=seed, config=config, epoch=epochs, train_seconds=elapsed,
                 label_ratio=None, mask_ratio=None, split_file=portable_path(split_path),
                 validation_loss=val_loss, validation_accuracy=val_acc)
    summary = dict(method="rotation", best_epoch=best["epoch"], best_validation_loss=best["validation_loss"],
                   checkpoint_epoch=epochs, checkpoint=portable_path(checkpoint), train_seconds=elapsed,
                   validation_loss=val_loss, validation_accuracy=val_acc, device=str(device),
                   torch_version=str(torch.__version__), platform=platform.platform(),
                   threads=torch.get_num_threads())
    with atomic_output(checkpoint) as tmp:
        torch.save(state, tmp)
    for filename, data in [("config.json", config), ("summary.json", summary)]:
        with atomic_output(output / filename) as tmp:
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return summary
