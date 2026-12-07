"""Shared reconstruction decoder maintained by member 2."""

from torch import nn


class Decoder(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, 64 * 7 * 7),
            nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z):
        """Map features of shape [B, 128] to images of shape [B, 1, 28, 28]."""
        return self.layers(z)
