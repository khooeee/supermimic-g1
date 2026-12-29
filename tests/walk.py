"""A made-up motion for the tests, so they need no download: standing while swinging the arms."""

import torch

from supermimic_g1.motion import Motion
from supermimic_g1.robot import JOINT_NAMES, STAND_JOINTS


def made_up_motion(steps: int = 200) -> Motion:
    positions = torch.zeros(steps, 36, dtype=torch.float64)
    positions[:, 2], positions[:, 3] = 0.76, 1.0
    positions[:, 7:] = torch.tensor(STAND_JOINTS)
    swing = 0.3 * torch.sin(torch.arange(steps) * 0.1)
    positions[:, 7 + JOINT_NAMES.index("left_shoulder_pitch_joint")] += swing
    positions[:, 7 + JOINT_NAMES.index("right_shoulder_pitch_joint")] -= swing
    return Motion(positions)
