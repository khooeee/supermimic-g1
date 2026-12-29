"""One G1 and the recording it copies, drawn as pictures, for watching rather than training."""

from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic_g1.config import Config
from supermimic_g1.download import shell_folder
from supermimic_g1.g1_sim import G1Sim
from supermimic_g1.motion import Motion
from supermimic_g1.policy import Policy
from supermimic_g1.robot_model import SCENE, robot_model

WIDTH, HEIGHT = 1280, 640
RECORDING_COLOR = (0.15, 0.49, 0.88, 1.0)
SIDE_STEP = np.array([0.0, 1.0, 0.0])  # metres between the robot and the recording


class RobotView:
    def __init__(self, controller: str):
        saved = torch.load(controller, map_location="cpu")
        cfg = Config(**saved["config"])
        self.policy = Policy(cfg.policy_hidden)
        self.policy.load_state_dict(saved["policy"])
        self.motion = Motion.load(cfg.clip, cfg.clip_start, cfg.clip_seconds)
        self.sim = G1Sim(self.motion, 1, seed=1, threads=1)
        self.sim.EPISODE_STEPS = float("inf")

        names = [Path(mesh.file).name for mesh in mujoco.MjSpec.from_file(str(SCENE)).meshes]
        self.model = robot_model(meshes=shell_folder(names))
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = WIDTH, HEIGHT
        self.robot, self.recording = mujoco.MjData(self.model), mujoco.MjData(self.model)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3:] = 0  # hide the simple shapes used for touching
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.elevation, self.camera.azimuth = 3.6, -12, 130
        self.renderer = None  # made by the thread that draws
        self.jump_to(0.0)

    def jump_to(self, seconds: float) -> None:
        self._restart(round(seconds * 50))

    @torch.no_grad()
    def step(self, push: tuple[float, float] = (0.0, 0.0)) -> bool:
        """Move one control step (0.02 s), after a shove in m/s. True if the robot fell."""
        self.sim.speeds[0, :2] += torch.tensor(push, dtype=torch.float64)
        now, task = self.sim.observe(), self.sim.task
        result = self.sim.step(
            self.policy(task.observe(now["state"], now["last_action"], now["time"]))
        )
        fell = bool(result["terminated"])
        if fell or result["truncated"]:
            time = int(result["final_time"])
            self._restart(time if fell else 0)
        return fell

    def seconds(self) -> float:
        return self.sim.time.item() / 50

    def picture(self, overlay: bool) -> np.ndarray:
        """The robot in silver and the recording in blue, side by side or on the same spot."""
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        shift = 0 if overlay else SIDE_STEP
        self.robot.qpos[:] = self.sim.positions[0]
        self.recording.qpos[:] = self.motion.positions[self.sim.time[0]]
        middle = (self.robot.qpos[:3] + self.recording.qpos[:3] + shift) / 2
        self.recording.qpos[:3] += shift
        self.camera.lookat[:] = [*middle[:2], 0.75]
        mujoco.mj_forward(self.model, self.robot)
        mujoco.mj_forward(self.model, self.recording)
        self.renderer.update_scene(self.robot, self.camera, self.options)
        scene = self.renderer.scene
        first = scene.ngeom
        moving = mujoco.mjtCatBit.mjCAT_DYNAMIC
        mujoco.mjv_addGeoms(
            self.model, self.recording, self.options, mujoco.MjvPerturb(), moving, scene
        )
        for index in range(first, scene.ngeom):
            scene.geoms[index].matid = -1
            scene.geoms[index].rgba[:] = RECORDING_COLOR
        return self.renderer.render()

    def _restart(self, time: int) -> None:
        time = min(max(time, 0), self.motion.length - 50)
        self.sim.reset(torch.ones(1, dtype=torch.bool), torch.tensor([time]))
