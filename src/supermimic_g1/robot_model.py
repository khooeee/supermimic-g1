"""Builds the G1 for MuJoCo, with the soft motors of the paper."""

from pathlib import Path

import mujoco

from supermimic_g1.robot import DAMPING, DT, JOINT_NAMES, STIFFNESS, SUBSTEPS

SCENE = Path(__file__).parent / "g1" / "scene_mjx.xml"


def robot_model(meshes: Path | None = None) -> mujoco.MjModel:
    """`meshes` is the folder with the robot's shell, only needed for drawing it."""
    spec = mujoco.MjSpec.from_file(str(SCENE))
    if meshes:
        for mesh in spec.meshes:
            mesh.file = str(meshes / Path(mesh.file).name)
        spec.lights[0].type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL  # the same everywhere
        spec.material("groundplane").reflectance = 0
    else:
        for geom in [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]:
            spec.delete(geom)
        for mesh in list(spec.meshes):
            spec.delete(mesh)
    spec.option.timestep = DT / SUBSTEPS
    spec.option.iterations = 10
    spec.option.ls_iterations = 20
    model = spec.compile()
    assert [model.joint(i).name for i in range(1, model.njnt)] == JOINT_NAMES
    model.actuator_gainprm[:, 0] = STIFFNESS
    model.actuator_biasprm[:, 1] = [-value for value in STIFFNESS]
    model.actuator_biasprm[:, 2] = [-value for value in DAMPING]
    model.actuator_ctrllimited[:] = 0  # a soft motor must aim past a joint's end to push hard
    return model
