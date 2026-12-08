"""Fashion-MNIST data access and the shared split, maintained by member 1.

This module is the single data-side entry point: stratified split generation,
split index persistence, and the two loader factories used by all methods.
Paths from the configuration are resolved against the project root, so every
command works no matter which directory it is started from.

Only the standard library is imported at module scope, so ``--help`` keeps
working before PyTorch is installed.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.json"
NUM_CLASSES = 10


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Read the experiment configuration; relative paths resolve to the project root."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    return json.loads(config_path.read_text(encoding="utf-8"))


def resolve_path(value: str | Path) -> Path:
    """Turn a config-relative path into an absolute path under the project root."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def resolve_split_path(config: dict, split_file: str | Path | None = None) -> Path:
    """Return the shared split manifest path, defaulting to ``data/splits/seed-{seed}.json``."""
    if split_file is not None:
        return resolve_path(split_file)
    data = config["data"]
    return resolve_path(data["splits_dir"]) / f"seed-{data['split_seed']}.json"


@dataclass
class SplitManifest:
    """Fixed train/validation/test assignment shared by every method."""

    seed: int
    num_classes: int
    train_indices: list[int]
    validation_indices: list[int]
    label_indices: dict[float, list[int]] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        """Return the size of every partition, for logging and sanity checks."""
        result = {
            "train": len(self.train_indices),
            "validation": len(self.validation_indices),
        }
        for ratio, indices in self.label_indices.items():
            result[f"labels_{ratio}"] = len(indices)
        return result


def stratified_split(
    labels: Sequence[int],
    validation_size: int,
    seed: int,
    num_classes: int = NUM_CLASSES,
) -> tuple[list[int], list[int]]:
    """Draw a class-balanced validation set and return ``(train, validation)`` indices.

    Each class contributes ``validation_size // num_classes`` samples, with the
    remainder handed to the first classes in order. The draw uses a dedicated
    ``random.Random(seed)`` stream, so the same seed always yields the same split.
    """
    total = len(labels)
    if not 0 < validation_size < total:
        raise ValueError("validation_size must be positive and smaller than the dataset.")
    if validation_size < num_classes:
        raise ValueError("validation_size must cover at least one sample per class.")
    buckets: list[list[int]] = [[] for _ in range(num_classes)]
    for index, label in enumerate(labels):
        buckets[int(label)].append(index)
    base, extra = divmod(validation_size, num_classes)
    if any(len(bucket) < base + (1 if class_id < extra else 0)
           for class_id, bucket in enumerate(buckets)):
        raise ValueError("A class has too few samples for the requested validation size.")

    rng = random.Random(seed)  # dedicated stream: reproducible split
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for class_id, bucket in enumerate(buckets):
        rng.shuffle(bucket)
        take = base + (1 if class_id < extra else 0)
        validation_indices.extend(bucket[:take])
        train_indices.extend(bucket[take:])

    train_indices.sort()
    validation_indices.sort()
    if set(train_indices) & set(validation_indices):
        raise RuntimeError("Train and validation indices overlap.")
    return train_indices, validation_indices


def build_label_subsets(
    labels: Sequence[int],
    train_indices: Sequence[int],
    ratios: Sequence[float],
    seed: int,
    num_classes: int = NUM_CLASSES,
) -> dict[float, list[int]]:
    """Build nested, class-stratified label subsets of the training split.

    Ratios are processed in ascending order and drawn as prefixes of one
    shuffled per-class pool, so the 1% subset is always contained in the 10%
    subset. A separate ``random.Random(seed + 1)`` stream is used so that the
    label draw never depends on how the validation split was shuffled.
    """
    if not ratios:
        raise ValueError("At least one label ratio is required.")
    pools: list[list[int]] = [[] for _ in range(num_classes)]
    for index in train_indices:
        pools[int(labels[index])].append(index)

    rng = random.Random(seed + 1)
    for pool in pools:
        rng.shuffle(pool)

    subsets: dict[float, list[int]] = {}
    previous: set[int] = set()
    for ratio in sorted(float(ratio) for ratio in ratios):
        if not 0 < ratio <= 1:
            raise ValueError("Label ratios must fall in (0, 1].")
        selected: list[int] = []
        for pool in pools:
            count = min(max(1, int(round(len(pool) * ratio))), len(pool))
            selected.extend(pool[:count])
        current = set(selected)
        if not previous.issubset(current):
            raise RuntimeError("Label subsets are not nested; check the rounding rule.")
        previous = current
        subsets[ratio] = sorted(selected)

    allowed = set(train_indices)
    if not previous.issubset(allowed):
        raise RuntimeError("Label subsets must stay inside the training split.")
    return subsets


def build_split_manifest(
    labels: Sequence[int],
    validation_size: int,
    ratios: Sequence[float],
    seed: int,
    num_classes: int = NUM_CLASSES,
) -> SplitManifest:
    """Create the full split manifest from the training labels in one call."""
    train_indices, validation_indices = stratified_split(labels, validation_size, seed, num_classes)
    label_indices = build_label_subsets(labels, train_indices, ratios, seed, num_classes)
    return SplitManifest(seed, num_classes, train_indices, validation_indices, label_indices)


def to_json_dict(manifest: SplitManifest, class_names: Sequence[str] | None = None) -> dict:
    """Serialize a manifest; ``label_indices`` keys stay readable floats ("0.01", "0.1")."""
    payload: dict = {
        "split_seed": manifest.seed,
        "num_classes": manifest.num_classes,
        "validation_size": len(manifest.validation_indices),
        "train_size": len(manifest.train_indices),
        "label_counts": {str(ratio): len(indices) for ratio, indices in manifest.label_indices.items()},
        "validation_indices": manifest.validation_indices,
        "train_indices": manifest.train_indices,
        "label_indices": {str(ratio): indices for ratio, indices in manifest.label_indices.items()},
    }
    if class_names is not None:
        payload["class_names"] = list(class_names)
    return payload


def save_split_manifest(manifest: SplitManifest, path: str | Path, class_names: Sequence[str] | None = None) -> Path:
    """Write the manifest as UTF-8 JSON, creating the parent directory."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(to_json_dict(manifest, class_names), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def load_split_manifest(path: str | Path) -> dict:
    """Read a split manifest and normalize the label-ratio keys to floats."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("train_indices", "validation_indices"):
        if key not in manifest:
            raise KeyError(f"The split manifest is missing {key}.")
    manifest["label_indices"] = {
        float(ratio): list(indices) for ratio, indices in manifest["label_indices"].items()
    }
    return manifest


class IndexedImageDataset:
    """Image-only view of a base dataset, so pretraining cannot read class labels."""

    def __init__(self, dataset, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        image, _ = self.dataset[self.indices[position]]
        return image


class IndexedClassificationDataset:
    """Classification view returning ``(image, label, official_train_index)``."""

    def __init__(self, dataset, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        index = self.indices[position]
        image, label = self.dataset[index]
        return image, label, index


def load_fashion_mnist(config: dict, train: bool, download: bool | None = None):
    """Return the torchvision Fashion-MNIST split with ToTensor (pixels in [0, 1])."""
    from torchvision.datasets import FashionMNIST
    from torchvision.transforms import ToTensor

    data = config["data"]
    root = resolve_path(data["root"])
    if download is None:
        download = bool(data.get("download", False))
    return FashionMNIST(root, train=train, transform=ToTensor(), download=download)


def build_pretrain_loader(
    config: dict,
    batch_size: int | None = None,
    num_workers: int | None = None,
    seed: int | None = None,
    split_file: str | Path | None = None,
):
    """Pretraining loader over all 54,000 training images, returning images only."""
    from torch.utils.data import DataLoader

    data = config["data"]
    manifest = load_split_manifest(resolve_split_path(config, split_file))
    dataset = IndexedImageDataset(load_fashion_mnist(config, train=True), manifest["train_indices"])
    generator = _generator(seed if seed is not None else data["split_seed"])
    return DataLoader(
        dataset,
        batch_size=batch_size or config["pretrain"]["batch_size"],
        shuffle=True,
        num_workers=data.get("num_workers", 0) if num_workers is None else num_workers,
        generator=generator,
    )


def build_classification_loader(
    config: dict,
    label_ratio: float | None = None,
    split: str = "train",
    batch_size: int | None = None,
    shuffle: bool | None = None,
    num_workers: int | None = None,
    seed: int | None = None,
    split_file: str | Path | None = None,
):
    """Classification loader returning ``(image, label, sample_id)`` for one split."""
    from torch.utils.data import DataLoader

    data = config["data"]
    manifest = load_split_manifest(resolve_split_path(config, split_file))
    if split == "test":
        dataset = load_fashion_mnist(config, train=False)
        indices: Sequence[int] = range(len(dataset))
        shuffle = False if shuffle is None else shuffle
    elif split == "validation":
        dataset = load_fashion_mnist(config, train=True)
        indices = manifest["validation_indices"]
        shuffle = False if shuffle is None else shuffle
    elif split == "train":
        if label_ratio is None:
            raise ValueError("A label ratio is required for the labeled training split.")
        dataset = load_fashion_mnist(config, train=True)
        try:
            indices = manifest["label_indices"][float(label_ratio)]
        except KeyError:
            raise KeyError(f"The split manifest has no {label_ratio} label subset.") from None
        shuffle = True if shuffle is None else shuffle
    else:
        raise ValueError("split must be 'train', 'validation', or 'test'.")

    generator = _generator(seed if seed is not None else data["split_seed"])
    return DataLoader(
        IndexedClassificationDataset(dataset, indices),
        batch_size=batch_size or config["classification"]["batch_size"],
        shuffle=shuffle,
        num_workers=data.get("num_workers", 0) if num_workers is None else num_workers,
        generator=generator,
    )


def _generator(seed: int):
    """Build a seeded torch generator so shuffling is reproducible."""
    import torch

    return torch.Generator().manual_seed(int(seed))
