import torch
from walk import made_up_motion

from supermimic_g1.g1_sim import G1Sim


def test_robots_that_fall_start_again_near_the_recording():
    sim = G1Sim(made_up_motion(), 8)
    sim.positions[:, 2] = 1.2  # far from where the recording is
    result = sim.step(torch.zeros(8, 29))
    assert result["terminated"].all()
    assert (sim.age == 0).all()
    assert (sim.task.error(sim.state, sim.time) < 1).all()


def test_standing_still_keeps_robots_up_for_a_while():
    sim = G1Sim(made_up_motion(), 32)
    fell = torch.zeros(32, dtype=torch.bool)
    for _ in range(15):
        fell |= sim.step(torch.zeros(32, 29))["terminated"]
    assert not fell.any()


def test_each_robot_is_built_differently_and_told_so():
    sim = G1Sim(made_up_motion(), 8)
    grips = torch.tensor([model.pair_friction[0, 0] for model in sim.models]).float()
    assert torch.allclose(grips, 0.75 + 0.45 * sim.context[:, 0])
    assert len(set(grips.tolist())) == 8
