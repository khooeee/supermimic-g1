import mujoco
import numpy as np
import torch
from walk import made_up_motion

from supermimic_g1.kinematics import Kinematics
from supermimic_g1.motion import Motion
from supermimic_g1.mujoco_state import mujoco_state
from supermimic_g1.robot import DT, TRACKED_BODIES
from supermimic_g1.robot_model import robot_model
from supermimic_g1.rotations import quat_multiply, quat_to_matrix, turn_to_matrix, turn_to_quat


def test_body_parts_are_where_mujoco_puts_them():
    model = robot_model()
    data = mujoco.MjData(model)
    random = np.random.default_rng(0)
    data.qpos[:] = random.uniform(-1, 1, model.nq)
    data.qpos[3:7] /= np.linalg.norm(data.qpos[3:7])
    data.qvel[:] = random.uniform(-2, 2, model.nv)
    mujoco.mj_forward(model, data)
    state = mujoco_state(torch.tensor(data.qpos)[None], torch.tensor(data.qvel)[None])
    position, rotation, velocity, spin = Kinematics(model, "cpu")(state)
    for i, name in enumerate(TRACKED_BODIES):
        body, speeds = model.body(name).id, np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, speeds, 0)
        assert np.allclose(position[0, i], data.xpos[body], atol=1e-5)
        assert np.allclose(rotation[0, i], data.xmat[body].reshape(3, 3), atol=1e-5)
        assert np.allclose(velocity[0, i], speeds[3:], atol=1e-4)
        assert np.allclose(spin[0, i], speeds[:3], atol=1e-4)


def test_small_turns_agree_with_quaternions():
    turn = torch.tensor([[0.0, 0.0, 0.0], [0.3, -0.2, 0.4]], dtype=torch.float64)
    assert torch.allclose(turn_to_matrix(turn), quat_to_matrix(turn_to_quat(turn)), atol=1e-7)


def test_recorded_speeds_match_how_the_recording_moves():
    steps = torch.arange(50, dtype=torch.float64)
    positions = made_up_motion(50).positions
    positions[:, 0] = 1.2 * DT * steps  # 1.2 m/s forwards
    turning = torch.stack([0 * steps, 0 * steps, 0.5 * DT * steps], -1)  # half a radian a second
    positions[:, 3:7] = quat_multiply(turn_to_quat(turning), positions[:, 3:7])
    speeds = Motion(positions).speeds
    assert torch.allclose(speeds[:, 0], torch.full((50,), 1.2, dtype=torch.float64))
    assert torch.allclose(speeds[:, 5], torch.full((50,), 0.5, dtype=torch.float64))
