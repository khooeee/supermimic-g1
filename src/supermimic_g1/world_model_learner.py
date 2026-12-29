"""Step 2 of the loop: teach the world model to predict the simulator (Eq. 1)."""

import torch

from supermimic_g1.config import Config
from supermimic_g1.optimizers import Optimizers
from supermimic_g1.replay_buffer import ReplayBuffer
from supermimic_g1.robot import (
    JOINT_SPEEDS,
    JOINTS,
    POSITION,
    ROTATION,
    SPIN,
    STATE_DIM,
    VELOCITY,
)
from supermimic_g1.world_model import WorldModel

# An error this big counts as 1 in the loss: metres, radians, then the same per second.
NOMINAL_ERROR = {
    POSITION: 0.01,
    ROTATION: 0.02 * 2**0.5,  # nine matrix entries; this makes their total match an angle
    JOINTS: 0.1,
    VELOCITY: None,  # not scored in the paper: position and rotation already cover them
    SPIN: None,
    JOINT_SPEEDS: 3.14,
}


class WorldModelLearner:
    def __init__(self, world_model: WorldModel, cfg: Config):
        self.world_model, self.cfg = world_model, cfg
        self.optimizers = Optimizers(world_model, cfg.lr)
        weight = torch.zeros(STATE_DIM)
        for part, error in NOMINAL_ERROR.items():
            weight[part] = 1 / error**2 if error else 0.0
        self.weight = (weight / (weight > 0).sum()).to(cfg.device)

    def update(self, buffer: ReplayBuffer) -> torch.Tensor:
        self.world_model.requires_grad_(True)
        total = 0.0
        for _ in range(self.cfg.wm_batches):
            loss = self.loss(buffer.sample(self.cfg.window + 1, self.cfg.wm_batch_size))
            self.optimizers.step(loss)
            total = total + loss.detach()
        return total / self.cfg.wm_batches

    def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Start from a logged state, replay the logged actions, compare every step."""
        state, predicted = batch["state"][0], []
        for j in range(self.cfg.window):
            state = self.world_model(state, batch["action"][j], batch["context"][0])
            predicted.append(state)
        miss = torch.stack(predicted) - batch["state"][1:]
        return (miss.square() * self.weight).sum(-1).mean()
