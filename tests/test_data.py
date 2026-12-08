"""Tests for the shared split, label subsets and the image-only loaders (member 1).

Run from the project root:

    python -m unittest discover -s tests
"""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from utils.dataset import (
    NUM_CLASSES,
    IndexedClassificationDataset,
    IndexedImageDataset,
    build_label_subsets,
    build_split_manifest,
    load_config,
    load_split_manifest,
    save_split_manifest,
    stratified_split,
)

TOTAL = 60000
VALIDATION = 6000


def balanced_labels(total: int = TOTAL, num_classes: int = NUM_CLASSES) -> list[int]:
    """Fixture labels where every class holds an equal number of samples."""
    return [index % num_classes for index in range(total)]


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.labels = balanced_labels()

    def test_validation_is_balanced_and_disjoint(self):
        train_indices, validation_indices = stratified_split(self.labels, VALIDATION, 42)
        self.assertEqual(len(train_indices), TOTAL - VALIDATION)
        self.assertEqual(len(validation_indices), VALIDATION)
        self.assertFalse(set(train_indices) & set(validation_indices))
        self.assertEqual(len(set(train_indices) | set(validation_indices)), TOTAL)
        per_class = [self.labels[index] for index in validation_indices]
        for class_id in range(NUM_CLASSES):
            self.assertEqual(per_class.count(class_id), VALIDATION // NUM_CLASSES)

    def test_split_is_reproducible_and_seed_sensitive(self):
        first = stratified_split(self.labels, VALIDATION, 42)
        second = stratified_split(self.labels, VALIDATION, 42)
        other = stratified_split(self.labels, VALIDATION, 7)
        self.assertEqual(first, second)
        self.assertNotEqual(first[1], other[1])

    def test_validation_size_must_leave_training_samples(self):
        with self.assertRaises(ValueError):
            stratified_split(self.labels, TOTAL, 42)
        with self.assertRaises(ValueError):
            stratified_split(self.labels, 0, 42)


class LabelSubsetTests(unittest.TestCase):
    def setUp(self):
        self.labels = balanced_labels()
        self.train_indices, self.validation_indices = stratified_split(self.labels, VALIDATION, 42)

    def test_subsets_have_expected_sizes_and_are_nested(self):
        subsets = build_label_subsets(self.labels, self.train_indices, [0.1, 0.01], 42)
        self.assertEqual(set(subsets), {0.01, 0.1})
        self.assertEqual(len(subsets[0.01]), 540)
        self.assertEqual(len(subsets[0.1]), 5400)
        self.assertTrue(set(subsets[0.01]).issubset(subsets[0.1]))
        for ratio, expected in ((0.01, 54), (0.1, 540)):
            per_class = [self.labels[index] for index in subsets[ratio]]
            for class_id in range(NUM_CLASSES):
                self.assertEqual(per_class.count(class_id), expected)

    def test_subsets_stay_inside_training_and_outside_validation(self):
        subsets = build_label_subsets(self.labels, self.train_indices, [0.01, 0.1], 42)
        train = set(self.train_indices)
        validation = set(self.validation_indices)
        for indices in subsets.values():
            self.assertTrue(set(indices).issubset(train))
            self.assertFalse(set(indices) & validation)
            self.assertEqual(len(indices), len(set(indices)))

    def test_invalid_ratio_is_rejected(self):
        with self.assertRaises(ValueError):
            build_label_subsets(self.labels, self.train_indices, [0.0], 42)
        with self.assertRaises(ValueError):
            build_label_subsets(self.labels, self.train_indices, [1.5], 42)


class ManifestTests(unittest.TestCase):
    def test_manifest_round_trips_with_float_keys(self):
        labels = balanced_labels(600, 10)
        manifest = build_split_manifest(labels, 100, [0.01, 0.1], 42)
        self.assertEqual(len(manifest.validation_indices), 100)
        with tempfile.TemporaryDirectory() as workspace:
            path = Path(workspace) / "splits" / "seed-42.json"
            save_split_manifest(manifest, path)
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("validation_indices", raw)
            self.assertEqual(set(raw["label_indices"]), {"0.01", "0.1"})
            loaded = load_split_manifest(path)
        self.assertEqual(set(loaded["label_indices"]), {0.01, 0.1})
        self.assertEqual(loaded["validation_indices"], manifest.validation_indices)
        self.assertEqual(loaded["label_indices"][0.1], manifest.label_indices[0.1])

    def test_default_config_exposes_split_settings(self):
        config = load_config()
        self.assertEqual(config["data"]["split_seed"], 42)
        self.assertEqual(config["data"]["validation_size"], VALIDATION)
        self.assertEqual(config["data"]["label_ratios"], [0.01, 0.1])


class FakeDataset:
    """Minimal stand-in for a torchvision dataset returning ``(image, label)``."""

    def __init__(self, size: int = 8):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index: int):
        image = torch.full((1, 28, 28), index / self.size, dtype=torch.float32)
        return image, index % NUM_CLASSES


class LoaderViewTests(unittest.TestCase):
    def test_pretrain_view_drops_labels(self):
        dataset = IndexedImageDataset(FakeDataset(), range(4))
        image = dataset[0]
        self.assertIsInstance(image, torch.Tensor)
        self.assertEqual(tuple(image.shape), (1, 28, 28))
        self.assertEqual(len(dataset), 4)

    def test_classification_view_returns_official_index(self):
        dataset = IndexedClassificationDataset(FakeDataset(), [3, 5])
        image, label, sample_id = dataset[1]
        self.assertEqual(tuple(image.shape), (1, 28, 28))
        self.assertEqual(label, 5)
        self.assertEqual(sample_id, 5)


if __name__ == "__main__":
    unittest.main()
