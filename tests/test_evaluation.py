"""Regression tests for frozen evaluation and result exports using synthetic images."""

import csv
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import Dataset

import evaluate
import linear_probe
from utils.evaluation import EvaluationRun, load_checkpoint, load_classification_split, load_frozen_encoder
from utils.metrics import classification_metrics


class SyntheticFashionMNIST(Dataset):
    def __init__(self, root, train, transform, download):
        self.size = 40 if train else 20

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return torch.full((1, 28, 28), index / self.size), index % 10


class SyntheticEncoder(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Flatten(), nn.Linear(28 * 28, 128), nn.BatchNorm1d(128))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.config = json.loads(
            (Path(__file__).resolve().parents[1] / "configs/default.json").read_text(encoding="utf-8")
        )
        self.config["data"]["splits_dir"] = str(self.root)
        self.config["outputs"]["checkpoints_dir"] = str(self.root / "checkpoints")
        self.config["outputs"]["results_dir"] = str(self.root / "results")
        self.config["classification"].update(epochs=2, batch_size=8)
        self.manifest = self.root / "seed-42.json"
        self.manifest.write_text(json.dumps({
            "validation_indices": list(range(20, 40)),
            "label_indices": {"0.01": list(range(10)), "0.1": list(range(20))},
        }), encoding="utf-8")

    def run_config(self, method="random", label_ratio=0.01):
        return EvaluationRun(self.config, method, 42, label_ratio, torch.device("cpu"))

    def test_random_probe_evaluates_without_changing_encoder(self):
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(self.config), encoding="utf-8")
        arguments = ["--config", str(config_path), "--method", "random", "--label-ratio", "0.01"]
        torch.manual_seed(42)
        expected_state = SyntheticEncoder().state_dict()
        run = self.run_config()
        with patch("utils.evaluation.Encoder", SyntheticEncoder):
            with patch("utils.evaluation.FashionMNIST", SyntheticFashionMNIST):
                with patch.object(sys, "argv", ["linear_probe.py", *arguments]):
                    linear_probe.main()
                with patch.object(sys, "argv", ["evaluate.py", *arguments, "--split", "validation"]):
                    evaluate.main()
                self.assertFalse((run.results_dir / "summary.csv").exists())
                with patch.object(sys, "argv", ["evaluate.py", *arguments]):
                    evaluate.main()

        state = torch.load(run.checkpoints_dir / f"{run.name}.pt", weights_only=True)
        for key, expected in expected_state.items():
            torch.testing.assert_close(state["encoder_state_dict"][key], expected, atol=0, rtol=0)
        with (run.results_dir / "predictions" / f"{run.name}_validation.csv").open() as file:
            validation_rows = list(csv.DictReader(file))
        self.assertEqual([int(row["sample_id"]) for row in validation_rows], list(range(20, 40)))
        with (run.results_dir / "summary.csv").open() as file:
            summary = list(csv.DictReader(file))
        self.assertEqual([row["method"] for row in summary], ["random"])
        self.assertTrue((run.results_dir / "figures" / f"{run.name}_test_confusion.png").is_file())

    def test_rejects_a_validation_sample_in_the_training_subset(self):
        self.manifest.write_text(json.dumps({
            "validation_indices": [1, 2],
            "label_indices": {"0.01": [0, 1]},
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overlaps"):
            load_classification_split(self.run_config(), "train")

    def test_loads_matching_pretraining_checkpoint_and_rejects_wrong_mask_ratio(self):
        path = self.root / "encoder.pt"
        run = self.run_config("masked_ae", 0.1)
        state = SyntheticEncoder().state_dict()
        torch.save({
            "encoder_state_dict": state, "method": run.method, "seed": run.seed, "config": self.config,
        }, path)
        with patch("utils.evaluation.Encoder", SyntheticEncoder):
            encoder = load_frozen_encoder(run, path)
            self.assertFalse(encoder.training)
            self.assertTrue(all(not parameter.requires_grad for parameter in encoder.parameters()))
            for key, value in encoder.state_dict().items():
                torch.testing.assert_close(value, state[key], atol=0, rtol=0)

            self.config["pretrain"]["mask"]["fixed_ratio"] = 0.25
            with self.assertRaisesRegex(ValueError, "fixed mask ratio"):
                load_frozen_encoder(run, path)

    def test_loads_unlabeled_encoder_checkpoint_at_both_label_budgets(self):
        path = self.root / "ae_seed42_encoder.pt"
        state = SyntheticEncoder().state_dict()
        torch.save({
            "encoder_state_dict": state, "method": "ae", "seed": 42, "label_ratio": None,
        }, path)

        with patch("utils.evaluation.Encoder", SyntheticEncoder):
            for ratio in (0.01, 0.1):
                with self.subTest(label_ratio=ratio):
                    run = self.run_config("ae", ratio)
                    encoder = load_frozen_encoder(run, path)
                    for key, value in encoder.state_dict().items():
                        torch.testing.assert_close(value, state[key], atol=0, rtol=0)
                    with self.assertRaisesRegex(ValueError, "label_ratio=None"):
                        load_checkpoint(path, run)

    def test_concurrent_mask_results_keep_all_variants_and_retry_updates_row(self):
        fixed40 = self.run_config("masked_ae", 0.1)
        alternate = json.loads(json.dumps(self.config))
        alternate["pretrain"]["mask"]["fixed_ratio"] = 0.25
        fixed25 = EvaluationRun(alternate, "masked_ae", 42, 0.1, torch.device("cpu"))
        progressive = self.run_config("progressive_masked_ae", 0.1)
        scores = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], num_classes=2)
        self.assertAlmostEqual(scores["accuracy"], 0.75)
        self.assertAlmostEqual(scores["macro_f1"], (2 / 3 + 4 / 5) / 2)

        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [
                pool.submit(evaluate.update_summary, run, scores, 1)
                for run in (fixed25, fixed40, progressive)
            ]
            for job in jobs:
                job.result()
        evaluate.update_summary(fixed25, scores, 2)
        with (fixed25.results_dir / "summary.csv").open() as file:
            summary = list(csv.DictReader(file))
        self.assertEqual({row["mask_ratio"] for row in summary}, {"0.25", "0.4", ""})
        self.assertEqual(len(summary), 3)
        self.assertEqual(next(row for row in summary if row["mask_ratio"] == "0.25")["train_seconds"], "2")
        self.assertTrue((fixed25.results_dir / "figures/mask_ablation_seed42_labels0.1.png").is_file())
