"""Noise and block masking utilities maintained by member 2."""

import math
import torch


def _check_images(x):
    if x.ndim != 4 or not x.is_floating_point():
        raise ValueError("Expected floating-point images [B, C, H, W].")


def add_gaussian_noise(x, std=0.25, generator=None):
    """Add Gaussian noise and clamp to [0, 1]; input images must use that range."""
    _check_images(x)
    if not math.isfinite(std) or std < 0:
        raise ValueError("std must be finite and nonnegative.")
    device = generator.device if generator is not None else x.device
    noise = torch.randn(x.shape, generator=generator, device=device, dtype=x.dtype)
    return (x + std * noise.to(x.device)).clamp(0, 1)


def make_mask(x, ratio, generator=None, patch_size=4):
    """Return masked images and a same-shaped mask with 1 on masked pixels."""
    _check_images(x)
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("ratio must be between 0 and 1.")
    if not isinstance(patch_size, int) or patch_size <= 0:
        raise ValueError("patch_size must be a positive integer.")
    batch, channels, height, width = x.shape
    if height % patch_size or width % patch_size:
        raise ValueError("Image dimensions must be divisible by patch_size.")
    rows, cols = height // patch_size, width // patch_size
    count = rows * cols
    masked_count = int(count * ratio + 0.5)
    device = generator.device if generator is not None else x.device
    order = torch.rand(batch, count, generator=generator, device=device).argsort(dim=1)
    patches = torch.zeros(batch, count, device=device, dtype=x.dtype)
    patches.scatter_(1, order[:, :masked_count], 1)
    mask = patches.reshape(batch, 1, rows, cols)
    mask = mask.repeat_interleave(patch_size, 2).repeat_interleave(patch_size, 3)
    mask = mask.to(x.device).expand(-1, channels, -1, -1)
    return x * (1 - mask), mask
