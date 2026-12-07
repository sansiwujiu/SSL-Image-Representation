"""Member 2 checks using synthetic images, independent of shared data/encoder."""

import unittest
import torch
from torch import nn

from models.autoencoder import Autoencoder, reconstruction_loss
from utils.corruption import add_gaussian_noise, make_mask


class ReconstructionTests(unittest.TestCase):
    def test_all_methods_backpropagate(self):
        x = torch.rand(2, 1, 28, 28)
        for method in ("ae", "dae", "masked_ae"):
            with self.subTest(method=method):
                encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, 128))
                model = Autoencoder(encoder=encoder)
                inputs, mask = x, None
                if method == "dae":
                    inputs = add_gaussian_noise(x)
                elif method == "masked_ae":
                    inputs, mask = make_mask(x, 0.4)
                output = model(inputs)
                self.assertEqual(output.shape, x.shape)
                self.assertTrue(((output >= 0) & (output <= 1)).all())
                loss = reconstruction_loss(output, x, mask)
                loss.backward()
                for module in (model.encoder, model.decoder):
                    self.assertTrue(any(p.grad.abs().sum() > 0 for p in module.parameters()))

    def test_mask_blocks_count_and_reproducibility(self):
        x = torch.ones(3, 1, 28, 28)
        a, mask = make_mask(x, 0.4, torch.Generator().manual_seed(42))
        b, other = make_mask(x, 0.4, torch.Generator().manual_seed(42))
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(mask, other)
        self.assertTrue((mask.sum(dim=(1, 2, 3)) == 20 * 16).all())
        blocks = mask.reshape(3, 1, 7, 4, 7, 4)
        torch.testing.assert_close(blocks, blocks[:, :, :, :1, :, :1].expand_as(blocks))
        torch.testing.assert_close(a + mask, x)
        torch.testing.assert_close(make_mask(x, 0)[0], x)
        self.assertEqual(make_mask(x, 1)[0].sum(), 0)

    def test_loss_only_uses_masked_pixels(self):
        prediction = torch.tensor([1., 100.], requires_grad=True)
        loss = reconstruction_loss(prediction, torch.zeros(2), torch.tensor([1., 0.]))
        self.assertEqual(loss.item(), 1)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([2., 0.]))
        self.assertEqual(reconstruction_loss(prediction, torch.zeros(2), torch.zeros(2)), 0)

    def test_noise_is_reproducible_and_does_not_mutate(self):
        x = torch.full((2, 1, 28, 28), 0.5)
        a = add_gaussian_noise(x, generator=torch.Generator().manual_seed(42))
        b = add_gaussian_noise(x, generator=torch.Generator().manual_seed(42))
        torch.testing.assert_close(a, b)
        self.assertTrue(((a >= 0) & (a <= 1)).all())
        self.assertFalse(torch.equal(a, x))
        self.assertTrue((x == 0.5).all())

    def test_invalid_parameters(self):
        x = torch.ones(1, 1, 28, 28)
        for ratio in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                make_mask(x, ratio)
        with self.assertRaises(ValueError):
            make_mask(x, 0.4, patch_size=3)
        with self.assertRaises(ValueError):
            add_gaussian_noise(x, std=-1)


if __name__ == "__main__":
    unittest.main()
