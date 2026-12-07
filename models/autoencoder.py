"""Shared reconstruction model; corrupt inputs before calling forward."""

import torch
from torch import nn

from models.decoder import Decoder
from models.encoder import Encoder


class Autoencoder(nn.Module):
    def __init__(self, encoder=None, decoder=None):
        super().__init__()
        self.encoder = Encoder() if encoder is None else encoder
        self.decoder = Decoder() if decoder is None else decoder

    def forward(self, x):
        return self.decoder(self.encoder(x))


def reconstruction_loss(reconstruction, target, mask=None):
    """Full-image MSE for AE/DAE, or mean MSE over masked pixels only.

    A zero mask returns differentiable zero. Targets use the [0, 1] range.
    """
    if reconstruction.shape != target.shape:
        raise ValueError("Reconstruction and target shapes must match.")
    error = (reconstruction - target).square()
    if mask is None:
        return error.mean()
    if mask.shape != target.shape:
        raise ValueError("Mask and target shapes must match.")
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("Mask must contain only 0 and 1.")
    return (error * mask).sum() / mask.sum().clamp_min(1)
