"""SONIC v1.1 training gains (g1_model_12_dex, no ankle x1.5) and effort limits.

Body limits follow G1_CYLINDER_MODEL_12_DEX_CFG in robots/g1.py. The training
robot fixes the fingers; our enabled Dex3 fingers use its URDF effort limits.
"""

import math

import numpy as np

from .dds_bridge import BODY_JOINT_NAMES, LEFT_HAND_JOINT_NAMES, RIGHT_HAND_JOINT_NAMES


GAIN_SCALE = 1.0
HAND_GAINS = (1.5 * GAIN_SCALE, 0.1 * GAIN_SCALE)


def load_joint_settings():
    # Same armature/frequency formulas as deployment policy_parameters.hpp.
    armatures = {"large": 0.025101925, "medium": 0.010177520, "small": 0.003609725, "wrist": 0.00425}
    kinds = ("large", "large", "medium", "large", "small", "small") * 2
    kinds += ("medium", "small", "small")
    kinds += ("small", "small", "small", "small", "small", "wrist", "wrist") * 2
    arm = np.asarray([armatures[name] for name in kinds])
    frequency = 10 * 2 * math.pi
    kp, kd = arm * frequency**2, 4 * arm * frequency
    kp[[4, 5, 10, 11, 13, 14]] *= 2
    kd[[4, 5, 10, 11, 13, 14]] *= 2
    gains = (kp * GAIN_SCALE, kd * GAIN_SCALE)
    body_limits = (
        139.0, 139.0, 88.0, 139.0, 50.0, 50.0,
        139.0, 139.0, 88.0, 139.0, 50.0, 50.0,
        88.0, 50.0, 50.0,
        25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,
        25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,
    )
    limits = dict(zip(BODY_JOINT_NAMES, body_limits))
    for name in LEFT_HAND_JOINT_NAMES + RIGHT_HAND_JOINT_NAMES:
        limits[name] = 2.45 if name.endswith("thumb_0_joint") else 1.4
    return gains, limits


JOINT_GAINS, JOINT_EFFORT_LIMITS = load_joint_settings()


def with_joint_gains(command, group):
    """Use scaled baseline gains without changing stored DDS targets."""
    if group == "body":
        kp, kd = JOINT_GAINS
    elif group in ("left_hand", "right_hand"):
        kp, kd = (np.full(7, value) for value in HAND_GAINS)
    else:
        raise ValueError(f"Unknown motor group: {group}")
    return dict(command, kp=kp.copy(), kd=kd.copy())
