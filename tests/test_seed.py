"""Tests for the shared seeding and logging helpers (A3, member 1)."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import torch

from utils.logging_utils import build_logger, log_metrics
from utils.seed import make_generator, read_seed, set_global_seed


class SeedTest(unittest.TestCase):
    def test_same_seed_reproduces_torch_and_python_streams(self):
        set_global_seed(42)
        first = torch.rand(4).tolist()
        first_py = [random.random() for _ in range(3)]

        set_global_seed(42)
        second = torch.rand(4).tolist()
        second_py = [random.random() for _ in range(3)]

        self.assertEqual(first, second)
        self.assertEqual(first_py, second_py)

    def test_different_seeds_diverge(self):
        set_global_seed(42)
        first = torch.rand(4).tolist()
        set_global_seed(7)
        second = torch.rand(4).tolist()
        self.assertNotEqual(first, second)

    def test_make_generator_is_independent_of_global_state(self):
        gen_a = make_generator(42)
        gen_b = make_generator(42)
        set_global_seed(7)  # moving the global RNG must not disturb the generator
        self.assertTrue(torch.equal(torch.rand(3, generator=gen_a), torch.rand(3, generator=gen_b)))

    def test_read_seed_override_beats_config(self):
        config = {"seeds": [42]}
        self.assertEqual(read_seed(config), 42)
        self.assertEqual(read_seed(config, 7), 7)


class LoggingTest(unittest.TestCase):
    def test_build_logger_writes_to_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = build_logger("unit_test_run", log_dir=Path(tmp))
            logger.info("hello %s", "world")
            for handler in logger.handlers:
                handler.flush()
            files = list(Path(tmp).glob("unit_test_run_*.log"))
            self.assertEqual(len(files), 1)
            self.assertIn("hello world", files[0].read_text(encoding="utf-8"))
            for handler in logger.handlers:
                handler.close()

    def test_build_logger_does_not_stack_handlers(self):
        first = build_logger("dup_logger", to_file=False)
        count = len(first.handlers)
        second = build_logger("dup_logger", to_file=False)
        self.assertIs(first, second)
        self.assertEqual(len(second.handlers), count)

    def test_log_metrics_formats_floats(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = build_logger("metric_test", log_dir=Path(tmp))
            log_metrics(logger, "epoch 1", {"loss": 0.5, "acc": 0.8123})
            for handler in logger.handlers:
                handler.flush()
            text = next(Path(tmp).glob("metric_test_*.log")).read_text(encoding="utf-8")
            self.assertIn("loss=0.5000", text)
            self.assertIn("acc=0.8123", text)
            for handler in logger.handlers:
                handler.close()


if __name__ == "__main__":
    unittest.main()
