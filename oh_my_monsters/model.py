"""Shared actor-critic network with legal-action masking."""

from torch import nn
from torch.distributions import Categorical
from .game import A

class Net(nn.Module):

    def __init__(self, n):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.policy = nn.Linear(64, len(A))
        self.value = nn.Linear(64, 1)

    def forward(self, x, mask):
        h = self.body(x)
        return (Categorical(logits=self.policy(h).masked_fill(~mask, -1000000000.0)), self.value(h).squeeze(-1))
