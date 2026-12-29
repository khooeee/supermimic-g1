"""The learned, differentiable copy of the simulator (f in the paper)."""

import torch
from torch import nn

from supermimic_g1.networks import Normalizer, build_mlp
from supermimic_g1.robot import (
    ACTION_SCALE,
    CONTEXT_DIM,
    DT,
    JOINT_SPEEDS,
    JOINTS,
    NUM_JOINTS,
    POSITION,
    ROTATION,
    SPIN,
    STAND_JOINTS,
    SUBSTEPS,
    VELOCITY,
)
from supermimic_g1.rotations import rotate, rotate_back, turn_to_matrix
from supermimic_g1.tracking_task import SENSED_DIM, TrackingTask


class WorldModel(nn.Module):
    """Predicts how every speed changes, then moves the robot to match.

    The network never sees where the robot is or which way it faces, because the floor is the same
    everywhere.
    """

    # Share of a control step's speed change that has built up, on average, over its substeps.
    SUBSTEP_COEFF = (SUBSTEPS + 1) / (2 * SUBSTEPS)

    def __init__(self, hidden: tuple[int, ...]):
        super().__init__()
        inputs = SENSED_DIM + NUM_JOINTS + CONTEXT_DIM
        self.normalizer = Normalizer(inputs)
        self.mlp = build_mlp(inputs, hidden, 6 + NUM_JOINTS)
        self.register_buffer("scale", torch.tensor(ACTION_SCALE))
        self.register_buffer("stand", torch.tensor(STAND_JOINTS))

    def inputs(self, state, action, context) -> torch.Tensor:
        aim = self.stand + self.scale * action
        return torch.cat([TrackingTask.sensed(state), aim, context], dim=-1)

    def forward(self, state, action, context) -> torch.Tensor:
        change = self.mlp(self.normalizer(self.inputs(state, action, context)))
        push, twist, joint_push = change.split([3, 3, NUM_JOINTS], dim=-1)
        velocity, spin, joint_speeds = (
            state[..., VELOCITY],
            state[..., SPIN],
            state[..., JOINT_SPEEDS],
        )
        rotation = state[..., ROTATION].unflatten(-1, (3, 3))

        moved = rotate(rotation, velocity + self.SUBSTEP_COEFF * push)
        turned = turn_to_matrix(DT * (spin + self.SUBSTEP_COEFF * twist))
        parts = [
            state[..., POSITION] + DT * moved,
            (rotation @ turned).flatten(-2),
            state[..., JOINTS] + DT * (joint_speeds + self.SUBSTEP_COEFF * joint_push),
            # Speeds are measured along the pelvis's axes, which have just turned.
            rotate_back(turned, velocity + push),
            rotate_back(turned, spin + twist),
            joint_speeds + joint_push,
        ]
        return torch.cat(parts, dim=-1)
