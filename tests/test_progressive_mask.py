import csv
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from utils import reconstruction_training as training
from utils.dataset import load_config
from utils.evaluation import EvaluationRun, load_frozen_encoder
from utils.mask_scheduler import mask_ratio
from utils.seed import set_global_seed


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.mask = load_config()["pretrain"]["mask"]

    def test_ten_epoch_block_counts(self):
        ratios = [mask_ratio(i, 10, self.mask) for i in range(10)]
        self.assertEqual((ratios[0], ratios[-1]), (0.1, 0.7))
        counts = [int(49 * ratio + 0.5) for ratio in ratios]
        self.assertEqual(counts, [5, 8, 11, 15, 18, 21, 25, 28, 31, 34])
        self.assertAlmostEqual(sum(counts) / 490, 0.4)

    def test_one_epoch(self):
        self.assertEqual(mask_ratio(0, 1, self.mask), 0.1)

    def test_invalid_epochs(self):
        for epoch, total in [(-1, 10), (10, 10), (0, 0)]:
            with self.assertRaises(ValueError):
                mask_ratio(epoch, total, self.mask)

    def test_invalid_schedule(self):
        for start, end in [(0, 0.7), (0.7, 0.1), (0.1, 1.1)]:
            with self.assertRaises(ValueError):
                mask_ratio(0, 10, dict(start_ratio=start, end_ratio=end))


class ProgressiveTrainingTests(unittest.TestCase):
    def test_final_epoch_and_fixed_validation(self):
        set_global_seed(42)
        config = load_config()
        images = torch.rand(4, 1, 28, 28)
        split = dict(train_indices=[0, 1], validation_indices=[2, 3])
        settings = dict(method="progressive_masked_ae", seed=42, epochs=2,
                        batch_size=2, lr=0.001, device="cpu", split_file=None, embedding_dim=128)
        loss = training.reconstruction_loss
        validation_losses = iter([0.01, 0.02])

        def controlled_loss(prediction, target, mask):
            if torch.is_grad_enabled():
                return loss(prediction, target, mask)
            return torch.tensor(next(validation_losses))

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            config["outputs"] = dict(checkpoints_dir=str(root / "weights"), results_dir=str(root))
            with (
                patch.object(training, "load_split_manifest", return_value=split),
                patch.object(training, "build_pretrain_loader", return_value=[images[:2]]),
                patch.object(training, "load_fashion_mnist", return_value=[(x, 0) for x in images]),
                patch.object(training, "reconstruction_loss", side_effect=controlled_loss),
            ):
                summary = training.run_pretrain(config, settings, logging.getLogger("test"))
            self.assertEqual(summary["best_epoch"], 1)
            state = torch.load(summary["checkpoint"], map_location="cpu", weights_only=True)
            self.assertEqual(state["epoch"], 2)
            self.assertIsNone(state["mask_ratio"])
            self.assertIsNone(state["label_ratio"])
            mask = state["config"]["pretrain"]["mask"]
            self.assertEqual((mask["train_seed"], mask["validation_seed"]), (142, 242))
            run = EvaluationRun(config, settings["method"], 42, 0.1, torch.device("cpu"))
            self.assertFalse(load_frozen_encoder(run).training)
            output = root / "pretrain" / run.encoder_name
            self.assertTrue((output / "mask_schedule.png").is_file())
            with (output / "history.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            for row, count in zip(rows, [5, 34]):
                self.assertAlmostEqual(float(row["train_mask_ratio"]), count / 49)
                self.assertAlmostEqual(float(row["validation_mask_ratio"]), 20 / 49)
