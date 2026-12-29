"""Where every tracked body part is and how it moves, from the pelvis and joints.

The same sums MuJoCo does, in PyTorch so gradients can flow through them.
"""

import mujoco
import torch

from supermimic_g1.robot import (
    JOINT_SPEEDS,
    JOINTS,
    POSITION,
    ROTATION,
    SPIN,
    TRACKED_BODIES,
    VELOCITY,
)
from supermimic_g1.rotations import quat_to_matrix, rotate


class Kinematics:
    def __init__(self, model: mujoco.MjModel, device: str):
        first = model.body("pelvis").id
        count = model.nbody - first
        self.parents = [int(model.body_parentid[first + i]) - first for i in range(count)]
        fixed = quat_to_matrix(torch.tensor(model.body_quat[first + 1 :]))
        axis = torch.tensor(model.jnt_axis[1:])
        x, y, z, zero = *axis.unbind(-1), torch.zeros(len(axis), dtype=axis.dtype)
        cross = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).unflatten(-1, (3, 3))

        def put(value):
            return value.to(torch.float32).to(device)

        self.offset = put(torch.tensor(model.body_pos[first + 1 :]))
        self.axis = put(axis)
        # A joint's rotation is fixed + sin(angle) * swing + (1 - cos(angle)) * bend.
        self.fixed, self.swing, self.bend = map(put, (fixed, fixed @ cross, fixed @ cross @ cross))
        self.levels = self._levels(device)
        order = [0] + [i + 1 for level, *_ in self.levels for i in level.tolist()]
        wanted = [model.body(name).id - first for name in TRACKED_BODIES]
        self.tracked = torch.tensor([order.index(body) for body in wanted], device=device)

    def _levels(self, device: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Joints grouped by how far they are from the pelvis, so each group is one sum."""
        levels, current = [], [0]
        while children := [i for i, p in enumerate(self.parents) if p in current]:
            joints = torch.tensor([i - 1 for i in children], device=device)
            above = torch.tensor([current.index(self.parents[i]) for i in children], device=device)
            levels.append((joints, above))
            current = children
        return levels

    def __call__(self, state: torch.Tensor):
        """Returns (position, rotation, velocity, spin) of the tracked parts, in world axes."""
        angle = state[..., JOINTS, None, None]
        turned = self.fixed + angle.sin() * self.swing + (1 - angle.cos()) * self.bend
        rate = state[..., JOINT_SPEEDS, None]
        rotation = state[..., ROTATION].unflatten(-1, (3, 3))
        level = (
            state[..., None, POSITION],
            rotation.unsqueeze(-3),
            rotate(rotation, state[..., VELOCITY]).unsqueeze(-2),
            rotate(rotation, state[..., SPIN]).unsqueeze(-2),
        )
        found = [level]
        for joints, above in self.levels:
            position, rotation, velocity, spin = (
                part.index_select(state.dim() - 1, above) for part in level
            )
            reach = rotate(rotation, self.offset[joints])
            turn = rotation @ turned.index_select(-3, joints)
            level = (
                position + reach,
                turn,
                velocity + torch.linalg.cross(spin, reach),
                spin + rotate(turn, self.axis[joints]) * rate.index_select(-2, joints),
            )
            found.append(level)
        axis = state.dim() - 1
        return tuple(torch.cat(p, axis).index_select(axis, self.tracked) for p in zip(*found))
