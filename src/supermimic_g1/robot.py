"""Facts about the Unitree G1: its motors, standing pose and how a state is written down."""

import math

DT = 0.02  # seconds per control step
SUBSTEPS = 4  # simulator steps per control step

# (name, motor rotor inertia, strongest torque in Nm, standing angle in radians)
_LEG = [
    ("hip_pitch", 0.010177520, 88, -0.312),
    ("hip_roll", 0.025101925, 139, 0.0),
    ("hip_yaw", 0.010177520, 88, 0.0),
    ("knee", 0.025101925, 139, 0.669),
    ("ankle_pitch", 0.00721945, 50, -0.363),
    ("ankle_roll", 0.00721945, 50, 0.0),
]
_WAIST = [
    ("waist_yaw", 0.010177520, 88, 0.0),
    ("waist_roll", 0.00721945, 50, 0.0),
    ("waist_pitch", 0.00721945, 50, 0.0),
]
_ARM = [
    ("shoulder_pitch", 0.003609725, 25, 0.2),
    ("shoulder_roll", 0.003609725, 25, 0.2),  # mirrored on the right
    ("shoulder_yaw", 0.003609725, 25, 0.0),
    ("elbow", 0.003609725, 25, 0.6),
    ("wrist_roll", 0.003609725, 25, 0.0),
    ("wrist_pitch", 0.00425, 5, 0.0),
    ("wrist_yaw", 0.00425, 5, 0.0),
]


def _side(side: str, parts: list) -> list:
    mirrored = {"shoulder_roll"} if side == "right" else set()
    return [(f"{side}_{n}", i, t, -a if n in mirrored else a) for n, i, t, a in parts]


_JOINTS = _side("left", _LEG) + _side("right", _LEG) + _WAIST
_JOINTS += _side("left", _ARM) + _side("right", _ARM)

JOINT_NAMES = [f"{name}_joint" for name, *_ in _JOINTS]
NUM_JOINTS = len(JOINT_NAMES)
STAND_JOINTS = [angle for *_, angle in _JOINTS]

# Soft motors, as in the paper: each acts like a heavily damped 10 Hz spring.
_FREQUENCY = 10 * 2 * math.pi
STIFFNESS = [inertia * _FREQUENCY**2 for _, inertia, *_ in _JOINTS]
DAMPING = [4 * inertia * _FREQUENCY for _, inertia, *_ in _JOINTS]
# An action of 1 pulls with a quarter of the motor's strength when standing still.
ACTION_SCALE = [
    0.25 * torque / stiffness for (_, _, torque, _), stiffness in zip(_JOINTS, STIFFNESS)
]
ACTION_LIMIT = 6.0

# Differences between robots: floor grip, then where the torso's weight sits (x, y, z in metres).
CONTEXT_LOW = [0.3, -0.025, -0.05, -0.05]
CONTEXT_HIGH = [1.2, 0.025, 0.05, 0.05]
CONTEXT_DIM = len(CONTEXT_LOW)

# A state: where the pelvis is, which way it points (a 3x3 matrix), the joint angles, then the
# speeds. The pelvis speeds are measured along the pelvis's own axes.
POSITION = slice(0, 3)
ROTATION = slice(3, 12)
JOINTS = slice(12, 41)
VELOCITY = slice(41, 44)
SPIN = slice(44, 47)
JOINT_SPEEDS = slice(47, 76)
STATE_DIM = 76

# The body parts compared with the recording. The pelvis comes first.
TRACKED_BODIES = ["pelvis"]
TRACKED_BODIES += [
    f"{side}_{part}_link"
    for side in ("left", "right")
    for part in ("hip_roll", "knee", "ankle_roll")
]
TRACKED_BODIES += ["torso_link"]
TRACKED_BODIES += [
    f"{side}_{part}_link"
    for side in ("left", "right")
    for part in ("shoulder_roll", "elbow", "wrist_yaw")
]
