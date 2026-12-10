"""Shared data and checkpoint contracts for downstream evaluation."""

import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

from models.encoder import Encoder


@dataclass(frozen=True)
class EvaluationRun:
    config: dict
    method: str
    seed: int
    label_ratio: float
    device: torch.device
    split_file: Path | None = None

    @property
    def mask_ratio(self):
        if self.method == "masked_ae":
            return self.config["pretrain"]["mask"]["fixed_ratio"]
        return None

    @property
    def encoder_name(self):
        method = self.method
        if self.mask_ratio is not None:
            method = f"{method}_mask{self.mask_ratio}"
        return f"{method}_seed{self.seed}"

    @property
    def name(self):
        return f"{self.encoder_name}_labels{self.label_ratio}"

    @property
    def checkpoints_dir(self):
        return Path(self.config["outputs"]["checkpoints_dir"])

    @property
    def results_dir(self):
        return Path(self.config["outputs"]["results_dir"])

    @property
    def batch_size(self):
        return self.config["classification"]["batch_size"]

    @property
    def embedding_dim(self):
        return self.config["model"]["embedding_dim"]


def load_run(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.label_ratio not in config["data"]["label_ratios"]:
        raise ValueError("The label ratio must be listed in the experiment config.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment. Use --device cpu.")
    seed = args.seed if args.seed is not None else config["seeds"][0]
    return EvaluationRun(
        config, args.method, seed, args.label_ratio, torch.device(args.device), args.split_file
    )


class IndexedSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        sample_id = self.indices[index]
        image, label = self.dataset[sample_id]
        return image, label, sample_id


def load_classification_split(run, split):
    data = run.config["data"]
    if split == "test":
        dataset = FashionMNIST(data["root"], train=False, transform=ToTensor(), download=False)
        return IndexedSubset(dataset, range(len(dataset)))

    split_file = run.split_file or Path(data["splits_dir"]) / f"seed-{data['split_seed']}.json"
    try:
        manifest = json.loads(split_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Missing shared split file {split_file}. Ask member 1 for it or pass --split-file."
        ) from None

    validation = manifest["validation_indices"]
    label_indices = {float(ratio): indices for ratio, indices in manifest["label_indices"].items()}
    labeled = label_indices[run.label_ratio]
    if set(labeled).intersection(validation):
        raise ValueError("The labeled training subset overlaps the validation split.")
    indices = validation if split == "validation" else labeled
    dataset = FashionMNIST(data["root"], train=True, transform=ToTensor(), download=False)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError(f"The {split} split must contain nonempty, unique indices.")
    if any(type(index) is not int or not 0 <= index < len(dataset) for index in indices):
        raise ValueError(f"The {split} split contains invalid Fashion-MNIST indices.")
    return IndexedSubset(dataset, indices)


def load_checkpoint(path, run, *, allow_unlabeled=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected a state dictionary in {path}.")
    expected = {
        "method": run.method, "seed": run.seed, "mask_ratio": run.mask_ratio,
    }
    if not allow_unlabeled or checkpoint.get("label_ratio") is not None:
        expected["label_ratio"] = run.label_ratio
    for field, value in expected.items():
        if field in checkpoint and checkpoint[field] != value:
            raise ValueError(f"{path} contains {field}={checkpoint[field]!r}, expected {value!r}.")
    if run.mask_ratio is not None and isinstance(checkpoint.get("config"), dict):
        ratio = checkpoint["config"].get("pretrain", {}).get("mask", {}).get("fixed_ratio")
        if ratio is not None and ratio != run.mask_ratio:
            raise ValueError(f"{path} uses a fixed mask ratio of {ratio}, expected {run.mask_ratio}.")
    return checkpoint


def restore_encoder(run, state_dict=None):
    encoder = Encoder()
    if state_dict is not None:
        encoder.load_state_dict(state_dict)
    return encoder.to(run.device).requires_grad_(False).eval()


def load_frozen_encoder(run, encoder_checkpoint=None):
    if run.method != "random":
        path = encoder_checkpoint or run.checkpoints_dir / f"{run.encoder_name}_encoder.pt"
        checkpoint = load_checkpoint(path, run, allow_unlabeled=True)
        return restore_encoder(run, checkpoint.get("encoder_state_dict", checkpoint))
    if encoder_checkpoint is not None:
        raise ValueError("The random baseline uses a newly initialized encoder.")
    return restore_encoder(run)


@torch.no_grad()
def encode_split(encoder, dataset, run):
    features, targets, sample_ids = [], [], []
    for images, labels, indices in DataLoader(dataset, batch_size=run.batch_size):
        features.append(encoder(images.to(run.device)).cpu())
        targets.append(labels)
        sample_ids.append(indices)
    if not features:
        raise ValueError("The image split is empty.")
    embeddings = torch.cat(features)
    if embeddings.ndim != 2 or embeddings.shape[1] != run.embedding_dim:
        raise ValueError(f"The encoder must produce [batch, {run.embedding_dim}] features.")
    return TensorDataset(embeddings, torch.cat(targets), torch.cat(sample_ids))


@torch.no_grad()
def predict(classifier, loader, device):
    classifier.eval()
    true_labels, predicted_labels, sample_ids = [], [], []
    for features, targets, indices in loader:
        predicted_labels.extend(classifier(features.to(device)).argmax(dim=1).cpu().tolist())
        true_labels.extend(targets.tolist())
        sample_ids.extend(indices.tolist())
    return true_labels, predicted_labels, sample_ids


@contextmanager
def atomic_output(path):
    """Write beside the destination and publish only after a successful write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
