"""Shared reconstruction decoder maintained by member 2."""

from torch import nn


class Decoder(nn.Module):
    def forward(self, z):
        """Map features of shape [B, 128] to images of shape [B, 1, 28, 28]."""
        raise NotImplementedError("Implement the reconstruction decoder.")
