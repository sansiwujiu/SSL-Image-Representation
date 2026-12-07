"""Linear classification head shared by linear probes and the supervised baseline."""

from torch import nn


class Classifier(nn.Module):
    def __init__(self, embedding_dim=128, num_classes=10):
        super().__init__()
        self.linear = nn.Linear(embedding_dim, num_classes)

    def forward(self, features):
        return self.linear(features)
