"""Unitree G1 constants taken from the SuperMimic tracking config.

SuperMimic builds ``SuperMimic-GenCoord-G1`` on mjlab's
``unitree_g1_flat_tracking_env_cfg``, which loads ``get_g1_robot_cfg()``
(knees-bent pose, per-motor position servos) and ``make_tracking_env_cfg``
(5 ms physics step, decimation 4). The armature and PD gains are the same
formulas as ``mjlab.asset_zoo.robots.unitree_g1.g1_constants``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

# mjlab ``SimulationCfg.mujoco.timestep`` and ``ManagerBasedRlEnvCfg.decimation``.
SIM_DT = 0.005
DECIMATION = 4
CONTROL_DT = SIM_DT * DECIMATION
EPISODE_LENGTH_S = 10.0

# mjlab's position servos are implicit in MuJoCo and are driven by a balancing policy.
# The same kp/kv, applied open-loop by Genesis, let the pelvis sag to the floor within 2 s.
# Scaling both gains by 10 holds the knees-bent pose (pelvis stays near 0.78 m).
HOLD_GAIN_SCALE = 10.0

# ``get_g1_robot_cfg`` uses ``KNEES_BENT_KEYFRAME``. Root quaternion is w-x-y-z.
ROOT_POS = (0.0, 0.0, 0.76)
ROOT_QUAT = (1.0, 0.0, 0.0, 0.0)

# mjlab tracking watches the torso. SuperMimic's gencoord config retargets the anchor to the pelvis.
ANCHOR_BODY_NAME = "pelvis"
BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)

# Capsule collision model that mjlab's G1 is derived from. Mesh files live beside it.
def g1_xml() -> Path:
    """Capsule G1 model from the installed MuJoCo Menagerie package."""
    override = __import__("os").environ.get("G1_XML")
    if override:
        return Path(override)
    import mujoco_menagerie

    path = mujoco_menagerie.get("unitree_g1").xml("g1_mjlab")
    if not path.is_file():
        raise FileNotFoundError(f"G1 MJCF not found: {path}")
    return path


# 10 Hz natural frequency, damping ratio 2, as in g1_constants.NATURAL_FREQ / DAMPING_RATIO.
_NATURAL_FREQ = 10 * 2.0 * 3.1415926535
_DAMPING_RATIO = 2.0


def _reflected_inertia(rotor_inertia, gear_ratio) -> float:
    """Reflected inertia of a two-stage planetary gearbox. The first stage ratio is 1."""
    return (
        rotor_inertia[0] * (gear_ratio[1] * gear_ratio[2]) ** 2
        + rotor_inertia[1] * gear_ratio[2] ** 2
        + rotor_inertia[2]
    )


def _pd(armature: float) -> tuple[float, float]:
    stiffness = armature * _NATURAL_FREQ**2
    damping = 2.0 * _DAMPING_RATIO * armature * _NATURAL_FREQ
    return stiffness, damping


_ARMATURE_5020 = _reflected_inertia((0.139e-4, 0.017e-4, 0.169e-4), (1, 1 + 46 / 18, 1 + 56 / 16))
_ARMATURE_7520_14 = _reflected_inertia((0.489e-4, 0.098e-4, 0.533e-4), (1, 4.5, 1 + 48 / 22))
_ARMATURE_7520_22 = _reflected_inertia((0.489e-4, 0.109e-4, 0.738e-4), (1, 4.5, 5))
_ARMATURE_4010 = _reflected_inertia((0.068e-4, 0.0, 0.0), (1, 5, 5))

_STIFFNESS_5020, _DAMPING_5020 = _pd(_ARMATURE_5020)
_STIFFNESS_7520_14, _DAMPING_7520_14 = _pd(_ARMATURE_7520_14)
_STIFFNESS_7520_22, _DAMPING_7520_22 = _pd(_ARMATURE_7520_22)
_STIFFNESS_4010, _DAMPING_4010 = _pd(_ARMATURE_4010)


@dataclass(frozen=True)
class Actuator:
    """One mjlab ``BuiltinPositionActuatorCfg`` group."""

    name: str
    pattern: re.Pattern[str]
    stiffness: float
    damping: float
    effort_limit: float
    armature: float
    velocity_limit: float

    @property
    def action_scale(self) -> float:
        """mjlab ``G1_ACTION_SCALE``: ``0.25 * effort_limit / stiffness``."""
        return 0.25 * self.effort_limit / self.stiffness


ACTUATORS = (
    Actuator(
        "5020",
        re.compile(r".*(?:elbow|shoulder_pitch|shoulder_roll|shoulder_yaw|wrist_roll)_joint"),
        _STIFFNESS_5020,
        _DAMPING_5020,
        25.0,
        _ARMATURE_5020,
        37.0,
    ),
    Actuator(
        "7520_14",
        re.compile(r"(?:.*_hip_pitch_joint|.*_hip_yaw_joint|waist_yaw_joint)"),
        _STIFFNESS_7520_14,
        _DAMPING_7520_14,
        88.0,
        _ARMATURE_7520_14,
        32.0,
    ),
    Actuator(
        "7520_22",
        re.compile(r"(?:.*_hip_roll_joint|.*_knee_joint)"),
        _STIFFNESS_7520_22,
        _DAMPING_7520_22,
        139.0,
        _ARMATURE_7520_22,
        20.0,
    ),
    Actuator(
        "4010",
        re.compile(r".*_wrist_(?:pitch|yaw)_joint"),
        _STIFFNESS_4010,
        _DAMPING_4010,
        5.0,
        _ARMATURE_4010,
        22.0,
    ),
    # Waist pitch/roll and the ankles are parallel 5020 pairs, so armature, gains, and effort are doubled.
    Actuator(
        "waist",
        re.compile(r"waist_(?:pitch|roll)_joint"),
        _STIFFNESS_5020 * 2,
        _DAMPING_5020 * 2,
        50.0,
        _ARMATURE_5020 * 2,
        37.0,
    ),
    Actuator(
        "ankle",
        re.compile(r".*_ankle_(?:pitch|roll)_joint"),
        _STIFFNESS_5020 * 2,
        _DAMPING_5020 * 2,
        50.0,
        _ARMATURE_5020 * 2,
        37.0,
    ),
)

_HOME_JOINTS = (
    (re.compile(r".*_hip_pitch_joint"), -0.1),
    (re.compile(r".*_knee_joint"), 0.3),
    (re.compile(r".*_ankle_pitch_joint"), -0.2),
    (re.compile(r".*_shoulder_pitch_joint"), 0.2),
    (re.compile(r".*_elbow_joint"), 1.28),
    (re.compile(r"left_shoulder_roll_joint"), 0.2),
    (re.compile(r"right_shoulder_roll_joint"), -0.2),
)


def actuator_for(joint_name: str) -> Actuator:
    matches = [actuator for actuator in ACTUATORS if actuator.pattern.fullmatch(joint_name)]
    if len(matches) != 1:
        raise KeyError(f"{joint_name} matched {[actuator.name for actuator in matches]}")
    return matches[0]


def home_joint_position(joint_name: str) -> float:
    for pattern, value in _HOME_JOINTS:
        if pattern.fullmatch(joint_name):
            return value
    return 0.0
