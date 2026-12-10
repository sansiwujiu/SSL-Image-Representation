"""Fashion-MNIST download, fixed stratified split and few-label indices (member 1).

Running this entry point produces the shared data contract that every other
module depends on:

* ``data/FashionMNIST/`` - torchvision layout, pixels kept as uint8 0-255 and
  converted to ``[0, 1]`` float tensors of shape ``[1, 28, 28]`` by ToTensor;
* ``data/splits/seed-42.json`` - ``validation_indices`` plus ``label_indices``
  keyed by ``"0.01"``/``"0.1"``, which is what ``utils/evaluation.py`` reads;
* ``data/processed/fashion_mnist.npz`` and ``dataset_info.json`` - a documented,
  self-contained export of the processed dataset for submission.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from utils.cli import make_parser
from utils.dataset import (
    build_split_manifest,
    load_config,
    load_fashion_mnist,
    resolve_path,
    resolve_split_path,
    save_split_manifest,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = make_parser("Download Fashion-MNIST, build the shared split and export the dataset.")
    parser.add_argument("--no-download", action="store_true",
                        help="Fail instead of downloading when the raw files are missing.")
    parser.add_argument("--split-file", type=Path, help="Override the split manifest path.")
    parser.add_argument("--skip-export", action="store_true",
                        help="Only write the split manifest, skip the npz export.")
    return parser.parse_args(argv)


def verify_manifest(manifest, labels, validation_size: int) -> None:
    """Fail loudly if the split violates the sizes or nesting rules of the plan."""
    total = len(labels)
    if len(manifest.validation_indices) != validation_size:
        raise ValueError("Validation size does not match the configuration.")
    if len(manifest.train_indices) != total - validation_size:
        raise ValueError("Training size does not match the configuration.")
    if len(set(manifest.train_indices) | set(manifest.validation_indices)) != total:
        raise ValueError("Train and validation splits must cover the whole training set.")
    if set(manifest.train_indices) & set(manifest.validation_indices):
        raise ValueError("Train and validation splits overlap.")

    ratios = sorted(manifest.label_indices)
    previous = set()
    for ratio in ratios:
        current = set(manifest.label_indices[ratio])
        if len(current) != len(manifest.label_indices[ratio]):
            raise ValueError(f"The {ratio} label subset contains duplicated indices.")
        if not current.issubset(set(manifest.train_indices)):
            raise ValueError(f"The {ratio} label subset leaves the training split.")
        if current & set(manifest.validation_indices):
            raise ValueError(f"The {ratio} label subset overlaps the validation split.")
        if not previous.issubset(current):
            raise ValueError(f"The {ratio} label subset is not nested in the larger ratios.")
        previous = current


def export_processed_dataset(config: dict, split_file: Path, class_names: list[str], manifest) -> Path:
    """Write one compressed npz plus a JSON description of the processed dataset."""
    import json

    import numpy as np

    processed_dir = resolve_path(config["data"].get("processed_dir", "data/processed"))
    processed_dir.mkdir(parents=True, exist_ok=True)
    train_set = load_fashion_mnist(config, train=True, download=False)
    test_set = load_fashion_mnist(config, train=False, download=False)

    archive = processed_dir / "fashion_mnist.npz"
    np.savez_compressed(
        archive,
        train_images=np.asarray(train_set.data, dtype=np.uint8),
        train_labels=np.asarray(train_set.targets, dtype=np.int64),
        test_images=np.asarray(test_set.data, dtype=np.uint8),
        test_labels=np.asarray(test_set.targets, dtype=np.int64),
        class_names=np.asarray(class_names),
    )

    info = {
        "source": "Fashion-MNIST (Xiao, Rasul, Vollgraf, 2017), https://github.com/zalandoresearch/fashion-mnist",
        "license": "MIT",
        "format": "npz; images uint8 in [0, 255] with shape [N, 28, 28], labels int64 in [0, 9]",
        "preprocessing": "ToTensor divides by 255 and returns float32 [1, 28, 28] in [0, 1]; no augmentation",
        "num_train": int(len(train_set)),
        "num_test": int(len(test_set)),
        "num_classes": len(class_names),
        "class_names": class_names,
        "split_file": str(split_file.relative_to(Path(__file__).resolve().parent).as_posix()),
        "split_seed": manifest.seed,
        "split_sizes": manifest.counts(),
        "label_counts": {str(ratio): len(indices) for ratio, indices in manifest.label_indices.items()},
        "generated_by": "prepare_data.py",
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "archive": archive.name,
    }
    info_path = processed_dir / "dataset_info.json"
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return archive


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    data = config["data"]
    download = not args.no_download

    try:
        train_set = load_fashion_mnist(config, train=True, download=download)
        load_fashion_mnist(config, train=False, download=download)  # test set is needed later
    except (RuntimeError, OSError) as error:
        print(f"Failed to obtain Fashion-MNIST: {error}")
        return 1

    labels = [int(label) for label in train_set.targets.tolist()]
    class_names = list(train_set.classes)
    manifest = build_split_manifest(
        labels,
        validation_size=int(data["validation_size"]),
        ratios=[float(ratio) for ratio in data["label_ratios"]],
        seed=int(data["split_seed"]),
        num_classes=int(data.get("num_classes", len(class_names))),
    )
    verify_manifest(manifest, labels, int(data["validation_size"]))

    split_file = resolve_split_path(config, args.split_file)
    save_split_manifest(manifest, split_file, class_names)
    print(f"Split written to {split_file}")
    print("Counts: " + ", ".join(f"{key}={value}" for key, value in manifest.counts().items()))

    if args.skip_export:
        return 0
    archive = export_processed_dataset(config, split_file, class_names, manifest)
    print(f"Processed dataset exported to {archive} ({archive.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
