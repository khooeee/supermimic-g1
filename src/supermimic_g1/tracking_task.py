"""The task: follow the recorded walk. The paper's goal, reward and fall rule (Appendix A).

Everything here is a plain formula, shared by the simulator and the imagined rollouts.
"""

import torch

from supermimic_g1.kinematics import Kinematics
from supermimic_g1.motion import Motion
from supermimic_g1.mujoco_state import mujoco_state
from supermimic_g1.robot import (
    CONTEXT_DIM,
    DT,
    JOINTS,
    NUM_JOINTS,
    POSITION,
    ROTATION,
    STAND_JOINTS,
)
from supermimic_g1.robot_model import robot_model
from supermimic_g1.rotations import rotate

GOAL_STEPS = [1 + 5 * i for i in range(10)]  # the next 0.9 seconds of the recording
SENSED_DIM = 10 + 2 * NUM_JOINTS
OBS_DIM = SENSED_DIM + NUM_JOINTS + len(GOAL_STEPS) * (2 * NUM_JOINTS + 9)
CRITIC_DIM = OBS_DIM + CONTEXT_DIM


class TrackingTask:
    MAX_REWARD = 5 * DT  # per step, for a perfect copy
    MAX_HEIGHT_ERROR = 0.25  # metres
    MAX_TILT_ERROR = 0.8
    SOFTNESS = 0.05
    JOINT_ROOM = 0.9  # share of each joint's range that costs nothing

    def __init__(self, motion: Motion, device: str):
        model = robot_model()
        self.kinematics = Kinematics(model, device)
        self.length = motion.length
        self.target = mujoco_state(motion.positions, motion.speeds).to(device)
        self.target_bodies = self.kinematics(self.target)
        self.target_joints = self.target[:, [*range(12, 41), *range(47, 76)]]
        self.goal_steps = torch.tensor(GOAL_STEPS, device=device)
        limits = torch.tensor(model.jnt_range[1:], dtype=torch.float32, device=device)
        middle, half = limits.mean(-1), (limits[:, 1] - limits[:, 0]) / 2 * self.JOINT_ROOM
        self.low, self.high = middle - half, middle + half
        self.stand = torch.tensor(STAND_JOINTS, device=device)

    @staticmethod
    def sensed(state: torch.Tensor) -> torch.Tensor:
        """The state without where the robot stands or which way it faces."""
        # Height, which way is up, then speeds and joints.
        return torch.cat([state[..., 2:3], state[..., 9:]], dim=-1)

    def observe(self, state, last_action, time) -> torch.Tensor:
        """What the policy sees: the robot, its last action and the next bit of the recording."""
        index = (time.unsqueeze(-1) + self.goal_steps).clamp(max=self.length - 1)
        target = self.target[index]
        rotation = state[..., ROTATION].unflatten(-1, (3, 3))
        away = (target[..., POSITION] - state[..., None, POSITION]) @ rotation
        facing = rotation.mT.unsqueeze(-3) @ target[..., ROTATION].unflatten(-1, (3, 3))
        goal = [self.target_joints[index], away, facing[..., :2].flatten(-2)]
        goal = torch.cat(goal, dim=-1).flatten(-2)
        return torch.cat([self.sensed(state), last_action, goal], dim=-1)

    def reward(self, state, action, last_action, time) -> torch.Tensor:
        """How close the robot is to the recording at `time`."""
        position, rotation, velocity, spin = self.kinematics(state)
        aims = [part[time] for part in self.target_bodies]
        root_miss = (position[..., 0, :] - aims[0][..., 0, :]).square().sum(-1)
        root_turn = _angle_squared(rotation[..., 0, :, :], aims[1][..., 0, :, :])
        aims = self._shift_to_robot(position[..., 0, :], rotation[..., 0, :, :], *aims)
        joints = state[..., JOINTS]
        past_end = (self.low - joints).clamp(min=0) + (joints - self.high).clamp(min=0)
        score = (
            0.5 * torch.exp(-root_miss / 0.3**2)
            + 0.5 * torch.exp(-root_turn / 0.4**2)
            + torch.exp(-_mean_miss(position, aims[0]) / 0.3**2)
            + torch.exp(-_angle_squared(rotation, aims[1]).mean(-1) / 0.4**2)
            + torch.exp(-_mean_miss(velocity, aims[2]) / 1.0**2)
            + torch.exp(-_mean_miss(spin, aims[3]) / 3.14**2)
            - 0.1 * (action - last_action).square().sum(-1)
            - 2.0 * past_end.sum(-1)
        )
        return DT * score

    @staticmethod
    def _shift_to_robot(position, rotation, aim_position, aim_rotation, aim_velocity, aim_spin):
        """Move the recording to where the robot stands and faces, so drift counts only once."""
        between = rotation @ aim_rotation[..., 0, :, :].mT
        cos, sin = between[..., 0, 0], between[..., 1, 0]
        size = (cos.square() + sin.square() + 1e-9).sqrt()
        cos, sin = cos / size, sin / size
        zero, one = torch.zeros_like(cos), torch.ones_like(cos)
        turn = torch.stack([cos, -sin, zero, sin, cos, zero, zero, zero, one], dim=-1)
        turn = turn.unflatten(-1, (3, 3)).unsqueeze(-3)
        start = aim_position[..., :1, :]
        here = torch.cat([position[..., None, :2], start[..., 2:]], dim=-1)
        return (
            here + rotate(turn, aim_position - start),
            turn @ aim_rotation,
            rotate(turn, aim_velocity),
            rotate(turn, aim_spin),
        )

    def error(self, state, time) -> torch.Tensor:
        """Above 1 means the robot has fallen."""
        aim = self.target[time]
        height = (state[..., 2] - aim[..., 2]).abs() / self.MAX_HEIGHT_ERROR
        tilt = (state[..., 11] - aim[..., 11]).abs() / self.MAX_TILT_ERROR
        return torch.maximum(height, tilt)

    def soft_termination(self, state, time) -> torch.Tensor:
        """A smooth stand-in for "fallen", so gradients can flow through survival."""
        return torch.sigmoid((self.error(state, time) - 1) / self.SOFTNESS)


def _mean_miss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).square().sum(-1).mean(-1)


def _angle_squared(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    cos = ((a * b).sum((-2, -1)) - 1) / 2
    return torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6)).square()
