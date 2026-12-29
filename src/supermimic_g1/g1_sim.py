"""The "real" simulator: many G1s in MuJoCo at once, on the processor, with no gradients."""

import copy

import mujoco
import numpy as np
import torch
from mujoco import rollout

from supermimic_g1.motion import Motion
from supermimic_g1.mujoco_state import mujoco_state
from supermimic_g1.robot import (
    ACTION_LIMIT,
    ACTION_SCALE,
    CONTEXT_DIM,
    CONTEXT_HIGH,
    CONTEXT_LOW,
    NUM_JOINTS,
    STAND_JOINTS,
    SUBSTEPS,
)
from supermimic_g1.robot_model import robot_model
from supermimic_g1.rotations import quat_multiply, turn_to_quat
from supermimic_g1.tracking_task import TrackingTask

# How far a fresh start may be from the recording: position, lean, joints, then their speeds.
START_NOISE = [0.05, 0.05, 0.01] + [0.1, 0.1, 0.2] + [0.1] * NUM_JOINTS
START_SPEED_NOISE = [0.5, 0.5, 0.2] + [0.52, 0.52, 0.78] + [0.0] * NUM_JOINTS


class G1Sim:
    EPISODE_STEPS = 500  # 10 seconds

    def __init__(self, motion: Motion, num_envs: int, seed: int = 0, threads: int = 8):
        self.motion, self.num_envs = motion, num_envs
        self.random = torch.Generator().manual_seed(seed)
        self.task = TrackingTask(motion, "cpu")
        self.context = self._noise(CONTEXT_DIM)
        base = robot_model()
        self.models = [_vary(base, spread) for spread in self.context.double().numpy()]
        self.workers = [mujoco.MjData(base) for _ in range(threads)]
        self.pool = rollout.Rollout(nthread=threads)
        self.scale, self.stand = torch.tensor(ACTION_SCALE), torch.tensor(STAND_JOINTS)
        self.positions = torch.zeros(num_envs, base.nq, dtype=torch.float64)
        self.speeds = torch.zeros(num_envs, base.nv, dtype=torch.float64)
        self.last_action = torch.zeros(num_envs, NUM_JOINTS)
        self.time = torch.zeros(num_envs, dtype=torch.long)
        self.age = torch.zeros(num_envs, dtype=torch.long)
        self.reset(torch.ones(num_envs, dtype=torch.bool))

    def observe(self) -> dict[str, torch.Tensor]:
        return {
            "state": self.state,
            "last_action": self.last_action,
            "time": self.time,
            "context": self.context,
        }

    def step(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        """Move every robot for one control step. Finished episodes restart straight away."""
        action = action.detach().cpu().clamp(-ACTION_LIMIT, ACTION_LIMIT)
        control = (self.stand + self.scale * action).double().numpy()
        control = np.repeat(control[:, None], SUBSTEPS, axis=1)
        clock = torch.zeros(self.num_envs, 1, dtype=torch.float64)
        start = torch.cat([clock, self.positions, self.speeds], dim=1).numpy()
        after, _ = self.pool.rollout(self.models, self.workers, start, control)
        after = torch.from_numpy(after[:, -1, 1:].copy())
        broken = ~after.isfinite().all(1)
        after[broken] = _standing(self.motion)
        after[broken, 2] = 0  # on the floor, so it counts as a fall
        self.positions, self.speeds = after.split([7 + NUM_JOINTS, 6 + NUM_JOINTS], dim=1)
        self.state = mujoco_state(self.positions, self.speeds)
        self.time, self.age = self.time + 1, self.age + 1

        terminated = self.task.error(self.state, self.time) > 1
        over = (self.age >= self.EPISODE_STEPS) | (self.time >= self.motion.length - 1)
        result = {
            "action": action,
            "terminated": terminated,
            "truncated": over & ~terminated,
            "final_state": self.state,
            "final_time": self.time,
        }
        self.last_action = action
        self.reset(terminated | over)
        return result

    def reset(self, mask: torch.Tensor, time: torch.Tensor | None = None) -> None:
        """Start near the recording, at `time` or at a random moment."""
        if time is None:
            time = torch.randint(self.motion.length - 50, (self.num_envs,), generator=self.random)
        positions, speeds = self.motion.positions[time], self.motion.speeds[time]
        shift = self._noise(6 + NUM_JOINTS) * torch.tensor(START_NOISE)
        lean = quat_multiply(turn_to_quat(shift[:, 3:6].double()), positions[:, 3:7])
        positions = torch.cat(
            [positions[:, :3] + shift[:, :3], lean, positions[:, 7:] + shift[:, 6:]], dim=1
        )
        speeds = speeds + self._noise(6 + NUM_JOINTS) * torch.tensor(START_SPEED_NOISE)
        rows = mask.unsqueeze(-1)
        self.positions = torch.where(rows, positions, self.positions)
        self.speeds = torch.where(rows, speeds, self.speeds)
        self.last_action = torch.where(rows, 0.0, self.last_action)
        self.time = torch.where(mask, time, self.time)
        self.age = torch.where(mask, 0, self.age)
        self.state = mujoco_state(self.positions, self.speeds)

    def _noise(self, width: int) -> torch.Tensor:
        """Even random numbers between -1 and 1."""
        return 2 * torch.rand(self.num_envs, width, generator=self.random) - 1


def _standing(motion: Motion) -> torch.Tensor:
    return torch.cat([motion.positions[0], torch.zeros(6 + NUM_JOINTS, dtype=torch.float64)])


def _vary(base: mujoco.MjModel, spread: np.ndarray) -> mujoco.MjModel:
    """A copy of the robot with its own floor grip and torso balance."""
    low, high = np.array(CONTEXT_LOW), np.array(CONTEXT_HIGH)
    grip, *shift = (high + low) / 2 + (high - low) / 2 * spread
    model = copy.copy(base)
    model.pair_friction[:, :2] = grip
    model.body_ipos[model.body("torso_link").id] += shift
    return model
