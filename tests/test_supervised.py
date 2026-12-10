"""Tests for the supervised baseline (A4, member 1)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

import train_supervised as ts


class SupervisedModelTest(unittest.TestCase):
    def test_forward_matches_the_shared_contract(self):
        model = ts.SupervisedCNN(embedding_dim=128, num_classes=10)
        logits = model(torch.rand(2, 1, 28, 28))
        self.assertEqual(tuple(logits.shape), (2, 10))  # logits, not probabilities

    def test_model_reuses_the_shared_encoder_and_classifier(self):
        from models.classifier import Classifier
        from models.encoder import Encoder

        model = ts.SupervisedCNN()
        self.assertIsInstance(model.encoder, Encoder)
        self.assertIsInstance(model.classifier, Classifier)
        total = sum(p.numel() for p in model.parameters())
        self.assertEqual(total, 420_352 + 128 * 10 + 10)

    def test_checkpoint_carries_the_loader_contract_fields(self):
        model = ts.SupervisedCNN()
        with tempfile.TemporaryDirectory() as tmp:
            path = ts.save_checkpoint(
                Path(tmp) / "supervised_seed42_labels0.01.pt",
                model,
                {"data": {"label_ratios": [0.01, 0.1]}},
                seed=42,
                label_ratio=0.01,
                epochs=10,
                train_seconds=1.5,
            )
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            for field in ("encoder_state_dict", "classifier_state_dict", "method",
                          "seed", "label_ratio", "mask_ratio", "config", "epoch"):
                self.assertIn(field, checkpoint)
            self.assertEqual(checkpoint["method"], "supervised")
            self.assertEqual(checkpoint["seed"], 42)
            self.assertIsNone(checkpoint["mask_ratio"])


class SettingsTest(unittest.TestCase):
    def test_unknown_label_ratio_is_rejected(self):
        args = ts.build_parser().parse_args(["--label-ratio", "0.5"])
        config = {"data": {"label_ratios": [0.01, 0.1], "num_classes": 10},
                  "classification": {"epochs": 10, "batch_size": 128, "learning_rate": 1e-3},
                  "model": {"embedding_dim": 128}, "seeds": [42]}
        with self.assertRaises(ValueError):
            ts.resolve_settings(args, config)

    def test_defaults_come_from_the_config(self):
        args = ts.build_parser().parse_args([])
        config = {"data": {"label_ratios": [0.01, 0.1], "num_classes": 10},
                  "classification": {"epochs": 10, "batch_size": 128, "learning_rate": 1e-3},
                  "model": {"embedding_dim": 128}, "seeds": [42]}
        settings = ts.resolve_settings(args, config)
        self.assertEqual(settings["label_ratios"], [0.01, 0.1])
        self.assertEqual(settings["epochs"], 10)
        self.assertEqual(settings["seed"], 42)


if __name__ == "__main__":
    unittest.main()
