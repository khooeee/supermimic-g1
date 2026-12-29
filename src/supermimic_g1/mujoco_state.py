"""Turns MuJoCo's own numbers into the state described in robot.py."""

import torch

from supermimic_g1.rotations import quat_to_matrix, rotate_back


def mujoco_state(positions: torch.Tensor, speeds: torch.Tensor) -> torch.Tensor:
    rotation = quat_to_matrix(positions[..., 3:7])
    velocity = rotate_back(rotation, speeds[..., :3])
    parts = [
        positions[..., :3],
        rotation.flatten(-2),
        positions[..., 7:],
        velocity,
        speeds[..., 3:],
    ]
    return torch.cat(parts, dim=-1).float()
