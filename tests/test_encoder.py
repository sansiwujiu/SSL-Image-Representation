"""Shape and checkpoint tests for the shared encoder (member 1).

Run from the project root:

    python -m unittest tests.test_encoder -v
"""

import unittest

import torch

from models.encoder import (
    DEFAULT_EMBEDDING_DIM,
    FLATTEN_DIM,
    Encoder,
)


class EncoderShapeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.encoder = Encoder().eval()

    def test_output_is_128_dimensional(self):
        with torch.no_grad():
            features = self.encoder(torch.rand(8, 1, 28, 28))
        self.assertEqual(tuple(features.shape), (8, DEFAULT_EMBEDDING_DIM))

    def test_single_sample_batch(self):
        with torch.no_grad():
            features = self.encoder(torch.rand(1, 1, 28, 28))
        self.assertEqual(tuple(features.shape), (1, 128))

    def test_intermediate_feature_map(self):
        with torch.no_grad():
            maps = self.encoder.features(torch.rand(2, 1, 28, 28))
        self.assertEqual(tuple(maps.shape), (2, 64, 7, 7))
        self.assertEqual(maps.numel() // maps.shape[0], FLATTEN_DIM)

    def test_embedding_dim_is_configurable(self):
        encoder = Encoder(embedding_dim=64)
        with torch.no_grad():
            features = encoder(torch.rand(3, 1, 28, 28))
        self.assertEqual(tuple(features.shape), (3, 64))
        self.assertEqual(encoder.embedding_dim, 64)

    def test_invalid_inputs_are_rejected(self):
        for bad_shape in ((8, 28, 28), (8, 3, 28, 28), (8, 1, 32, 32)):
            with self.assertRaises(ValueError):
                self.encoder(torch.rand(*bad_shape))

    def test_output_is_finite_and_differentiable(self):
        x = torch.rand(4, 1, 28, 28, requires_grad=False)
        features = self.encoder(x)
        self.assertTrue(torch.isfinite(features).all())
        features.sum().backward()
        grads = [parameter.grad for parameter in self.encoder.parameters()]
        self.assertTrue(all(grad is not None for grad in grads))
        self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))

    def test_state_dict_round_trip(self):
        reference = Encoder().eval()
        restored = Encoder().eval()
        restored.load_state_dict(reference.state_dict())
        x = torch.rand(2, 1, 28, 28)
        with torch.no_grad():
            self.assertTrue(torch.allclose(reference(x), restored(x), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
