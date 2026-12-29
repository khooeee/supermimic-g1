"""One recorded walk, already fitted to the G1's joints, at the robot's 50 steps a second."""

import numpy as np
import torch

from supermimic_g1.download import clip_file
from supermimic_g1.robot import DT, NUM_JOINTS
from supermimic_g1.rotations import quat_multiply, quat_to_turn, turn_to_quat

RECORDED_DT = 1 / 30


class Motion:
    """`positions` and `speeds` are in MuJoCo's own layout (qpos and qvel), one row per step."""

    def __init__(self, positions: torch.Tensor):
        self.positions = positions
        self.speeds = _speeds(positions)
        self.length = len(positions)

    @classmethod
    def load(cls, name: str, start: float = 0.0, seconds: float | None = None) -> "Motion":
        rows = torch.tensor(np.loadtxt(clip_file(name), delimiter=","))
        assert rows.shape[1] == 7 + NUM_JOINTS
        rows = rows[:, [0, 1, 2, 6, 3, 4, 5, *range(7, 7 + NUM_JOINTS)]]  # x y z w -> w x y z
        first = round(start / RECORDED_DT)
        last = len(rows) if seconds is None else first + round(seconds / RECORDED_DT) + 1
        return cls(_resample(rows[first:last]))


def _resample(rows: torch.Tensor) -> torch.Tensor:
    """Blend neighbouring frames to go from 30 to 50 per second."""
    at = torch.arange(0, len(rows) - 1, DT / RECORDED_DT, dtype=torch.float64)
    before = at.long().clamp(max=len(rows) - 2)
    share = (at - before).unsqueeze(-1)
    a, b = rows[before], rows[before + 1]
    blended = a + share * (b - a)
    turn = quat_to_turn(quat_multiply(_inverse(a[:, 3:7]), b[:, 3:7]))
    blended[:, 3:7] = quat_multiply(a[:, 3:7], turn_to_quat(share * turn))
    return blended


def _speeds(positions: torch.Tensor) -> torch.Tensor:
    """Change per second, from the step before to the step after."""
    before = torch.cat([positions[:1], positions[:-1]])
    after = torch.cat([positions[1:], positions[-1:]])
    gap = torch.full((len(positions), 1), 2 * DT, dtype=positions.dtype)
    gap[0] = gap[-1] = DT
    spin = quat_to_turn(quat_multiply(_inverse(before[:, 3:7]), after[:, 3:7]))
    moved = after - before
    return torch.cat([moved[:, :3], spin, moved[:, 7:]], dim=-1) / gap


def _inverse(q: torch.Tensor) -> torch.Tensor:
    return q * torch.tensor([1.0, -1, -1, -1], dtype=q.dtype)
