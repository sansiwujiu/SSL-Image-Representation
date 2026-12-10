"""Shared CNN encoder maintained by member 1.

The layer list is fixed by the project plan so that every self-supervised
method and the supervised baseline start from exactly the same network:

    Conv3x3(padding=1) + ReLU + MaxPool2  ->  32 x 14 x 14
    Conv3x3(padding=1) + ReLU + MaxPool2  ->  64 x  7 x  7
    Flatten + Linear(3136 -> embedding_dim)  ->  128

No BatchNorm or dropout is added: extra layers would change the parameter
count and make the between-method comparison unfair. Inputs are single-channel
images in [0, 1] with shape [B, 1, 28, 28]; outputs are [B, 128] by default.
"""

from __future__ import annotations

import torch
from torch import nn

IMAGE_SIZE = 28
IN_CHANNELS = 1
FEATURE_MAP = 7
FEATURE_CHANNELS = 64
FLATTEN_DIM = FEATURE_CHANNELS * FEATURE_MAP * FEATURE_MAP  # 3136
DEFAULT_EMBEDDING_DIM = 128


class Encoder(nn.Module):
    """Map ``[B, 1, 28, 28]`` images to ``[B, embedding_dim]`` features."""

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        self.embedding_dim = embedding_dim
        self.features = nn.Sequential(
            nn.Conv2d(IN_CHANNELS, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, FEATURE_CHANNELS, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.head = nn.Linear(FLATTEN_DIM, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return features for a batch of Fashion-MNIST images."""
        if x.ndim != 4 or x.shape[1:] != (IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                f"Encoder expects [B, {IN_CHANNELS}, {IMAGE_SIZE}, {IMAGE_SIZE}] inputs, "
                f"got {tuple(x.shape)}."
            )
        features = self.features(x)
        return self.head(torch.flatten(features, start_dim=1))
