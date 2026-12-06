"""Shared CNN encoder maintained by member 1."""

from torch import nn


class Encoder(nn.Module):
    def forward(self, x):
        """Map images of shape [B, 1, 28, 28] to features of shape [B, 128]."""
        raise NotImplementedError("Implement the shared CNN encoder.")
