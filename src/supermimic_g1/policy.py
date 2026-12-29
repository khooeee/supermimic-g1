"""The controller: turns what it sees into 29 motor targets, as shifts from standing."""

import torch
from torch import nn

from supermimic_g1.networks import Normalizer, build_mlp
from supermimic_g1.robot import ACTION_LIMIT, NUM_JOINTS
from supermimic_g1.tracking_task import OBS_DIM


class Policy(nn.Module):
    def __init__(self, hidden: tuple[int, ...]):
        super().__init__()
        self.normalizer = Normalizer(OBS_DIM)
        self.mlp = build_mlp(OBS_DIM, hidden, NUM_JOINTS)
        with torch.no_grad():  # start close to standing still
            self.mlp[-1].weight.mul_(0.1)
            self.mlp[-1].bias.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # Nearly unchanged for normal actions, but can never pass the limit.
        return ACTION_LIMIT * torch.tanh(self.mlp(self.normalizer(obs)) / ACTION_LIMIT)
