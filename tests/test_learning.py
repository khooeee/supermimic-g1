import pytest
import torch
from walk import made_up_motion

from supermimic_g1.config import Config
from supermimic_g1.motion import Motion
from supermimic_g1.ppo_trainer import PpoTrainer
from supermimic_g1.robot import DT, JOINT_SPEEDS, JOINTS
from supermimic_g1.supermimic_trainer import SuperMimicTrainer

SMALL = Config(
    device="cpu",
    num_envs=32,
    wm_batch_size=64,
    policy_batch_size=32,
    horizon=6,
    ppo_envs=32,
    wm_hidden=(64, 64),
    policy_hidden=(64, 64),
    critic_hidden=(64, 64),
)


@pytest.fixture(autouse=True)
def no_download(monkeypatch):
    monkeypatch.setattr(Motion, "load", lambda *_: made_up_motion())


def test_the_world_model_learns_to_predict_the_simulator():
    trainer = SuperMimicTrainer(SMALL)
    for _ in range(8):
        trainer._collect()
    first = trainer.world_model_learner.update(trainer.buffer)
    for _ in range(60):
        last = trainer.world_model_learner.update(trainer.buffer)
    assert last < first / 2


def test_replay_windows_match_what_the_simulator_did():
    """The state after each stored action must be the next stored state."""
    trainer = SuperMimicTrainer(SMALL)
    for _ in range(8):
        trainer._collect()
    batch = trainer.buffer.sample(3, 50)
    state = batch["state"]
    moved = state[1:, :, JOINTS] - state[:-1, :, JOINTS]
    average_speed = (state[1:, :, JOINT_SPEEDS] + state[:-1, :, JOINT_SPEEDS]) / 2
    assert (moved - DT * average_speed).abs().max() < 0.1
    assert torch.allclose(batch["last_action"][1:], batch["action"][:-1])
    assert (batch["time"][1:] == batch["time"][:-1] + 1).all()


def test_gradient_reaches_every_policy_weight_through_the_imagined_steps():
    trainer = SuperMimicTrainer(SMALL)
    trainer.iterate(0.0)
    start = {k: v[0] for k, v in trainer.buffer.sample(1, 32).items()}
    trainer.policy.zero_grad()
    trainer.policy_learner.imagine(start)[0].sum().backward()
    assert all(p.grad.abs().sum() > 0 for p in trainer.policy.parameters())


def test_ppo_runs_a_round():
    trainer = PpoTrainer(SMALL)
    before = [p.clone() for p in trainer.policy.parameters()]
    trainer.iterate(0.0)
    assert trainer.sim_steps == 24 * 32
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.policy.parameters()))
