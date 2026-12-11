"""Self-supervised rotation prediction on square images."""

import torch
from torch import nn

from models.encoder import DEFAULT_EMBEDDING_DIM


def rotate_batch(x, generator):
    """Sample one label per image. Label k denotes k counterclockwise quarter turns."""
    if x.ndim != 4 or x.shape[-2] != x.shape[-1]:
        raise ValueError("Expected square images with shape [B, C, H, H].")
    labels = torch.randint(4, (len(x),), generator=generator, device=generator.device)
    labels = labels.to(x.device)
    rotated = x.clone()
    for k in range(1, 4):
        selected = labels == k
        rotated[selected] = torch.rot90(x[selected], k, dims=(-2, -1))
    return rotated, labels


class RotationHead(nn.Module):
    """Map encoder features to four logits for cross-entropy training."""

    def __init__(self, embedding_dim=DEFAULT_EMBEDDING_DIM):
        super().__init__()
        self.linear = nn.Linear(embedding_dim, 4)

    def forward(self, features):
        return self.linear(features)
