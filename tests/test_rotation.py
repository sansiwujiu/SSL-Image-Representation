import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import train_pretrain
from models.rotation import rotate_batch, RotationHead
from utils import rotation_training as training
from utils.dataset import load_config
from utils.evaluation import EvaluationRun, load_frozen_encoder
from utils.seed import make_generator


class RotationTests(unittest.TestCase):
    def test_labels_match_counterclockwise_rotations(self):
        images = torch.arange(32 * 9).reshape(32, 1, 3, 3).float()
        original = images.clone()
        rotated, labels = rotate_batch(images, make_generator(42))
        self.assertEqual(labels.dtype, torch.long)
        self.assertEqual(labels.shape, (32,))
        self.assertEqual(set(labels.tolist()), {0, 1, 2, 3})
        for image, actual, k in zip(original, rotated, labels.tolist()):
            expected = image
            for _ in range(k):
                expected = expected.transpose(-1, -2).flip(-2)
            torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(images, original)

    def test_seeded_sequence_advances_and_replays(self):
        images = torch.zeros(32, 1, 28, 28)
        generator = make_generator(42)
        first = rotate_batch(images, generator)[1]
        second = rotate_batch(images, generator)[1]
        self.assertFalse(torch.equal(first, second))
        self.assertTrue(torch.equal(first, rotate_batch(images, make_generator(42))[1]))

    def test_singleton_and_head(self):
        images, labels = rotate_batch(torch.ones(1, 1, 28, 28), make_generator(42))
        self.assertEqual(images.shape, (1, 1, 28, 28))
        self.assertEqual(labels.shape, (1,))
        self.assertEqual(RotationHead()(torch.zeros(1, 128)).shape, (1, 4))

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            rotate_batch(torch.ones(2, 1, 5, 4), make_generator(42))

    def test_cli_exports_frozen_encoder(self):
        images = torch.rand(8, 1, 28, 28)
        split = dict(train_indices=list(range(5)), validation_indices=[5, 6, 7])
        config = load_config()
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            config["outputs"] = dict(checkpoints_dir=str(root / "weights"), results_dir=str(root))
            path = root / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with (
                patch.object(train_pretrain, "build_logger"),
                patch.object(training, "load_split_manifest", return_value=split),
                patch.object(training, "build_pretrain_loader", return_value=[images[:4], images[4:5]]),
                patch.object(training, "load_fashion_mnist", return_value=[(x, 0) for x in images]),
            ):
                result = train_pretrain.main(["--config", str(path), "--method", "rotation",
                                              "--seed", "17", "--epochs", "2", "--device", "cpu",
                                              "--log-dir", directory])
            self.assertEqual(result, 0)
            run = EvaluationRun(config, "rotation", 17, 0.1, torch.device("cpu"))
            encoder = load_frozen_encoder(run)
            self.assertFalse(encoder.training)
            self.assertEqual(encoder(images).shape, (8, 128))
            summary = json.loads((root / "pretrain" / run.encoder_name / "summary.json").read_text())
            self.assertFalse(Path(summary["checkpoint"]).is_absolute())
            state = torch.load(summary["checkpoint"], map_location="cpu", weights_only=True)
            self.assertEqual(state["epoch"], 2)
            self.assertIsNone(state["mask_ratio"])
            self.assertIsNone(state["label_ratio"])
            self.assertEqual(state["config"]["pretrain"]["rotation"]["validation_seed"], 217)
            RotationHead().load_state_dict(state["rotation_head_state_dict"])
