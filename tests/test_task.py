import torch
from walk import made_up_motion

from supermimic_g1.motion import Motion
from supermimic_g1.mujoco_state import mujoco_state
from supermimic_g1.rotations import quat_multiply, turn_to_quat
from supermimic_g1.tracking_task import OBS_DIM, TrackingTask

STILL = torch.zeros(1, 29)


def test_a_perfect_copy_earns_the_full_reward():
    task, time = TrackingTask(made_up_motion(), "cpu"), torch.tensor([40])
    state = task.target[time]
    full = torch.tensor([task.MAX_REWARD])
    assert torch.allclose(task.reward(state, STILL, STILL, time), full, rtol=1e-3)
    assert task.error(state, time) < 1
    assert task.observe(state, STILL, time).shape == (1, OBS_DIM)


def test_standing_elsewhere_costs_only_the_place_and_facing_terms():
    motion, time = made_up_motion(), torch.tensor([40])
    task = TrackingTask(motion, "cpu")
    turn = turn_to_quat(torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float64))
    moved = motion.positions.clone()
    moved[:, 0] += 5
    moved[:, 3:7] = quat_multiply(turn, moved[:, 3:7])
    moved = Motion(moved)
    state = mujoco_state(moved.positions, moved.speeds)[time]
    reward = task.reward(state, STILL, STILL, time) / task.MAX_REWARD
    assert torch.allclose(reward, torch.tensor([0.8]), atol=1e-3)


def test_lying_down_or_sinking_counts_as_a_fall():
    task, time = TrackingTask(made_up_motion(), "cpu"), torch.tensor([40])
    low = task.target[time].clone()
    low[:, 2] -= 0.3
    tipped = task.target[time].clone()
    tipped[:, 11] = 0.0  # the pelvis's up axis points sideways
    assert task.error(low, time) > 1 and task.error(tipped, time) > 1
