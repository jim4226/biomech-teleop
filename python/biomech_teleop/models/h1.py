"""An approximate kinematic model of a Unitree H1-class humanoid.

These are the joint names and travel limits used to drive the H1 in the
companion web portfolio. The arm segment lengths here are *approximate,
round numbers* for a humanoid of the H1's scale - enough to exercise the IK
and retargeting, not a substitute for the manufacturer URDF. They are labelled
as such so nothing downstream mistakes them for measured hardware parameters.
"""

from __future__ import annotations

import math

from ..kinematics import RevoluteJoint, SerialChain

# Joint travel limits (rad). Upper-body values follow the teleop ranges used in
# the web demo; leg values follow the H1 URDF ranges used for gait playback.
H1_JOINT_LIMITS = {
    "left_shoulder_pitch_joint": (-2.8, 2.8),
    "left_shoulder_roll_joint": (-0.3, 3.0),
    "left_shoulder_yaw_joint": (-1.5, 1.5),
    "left_elbow_joint": (-0.1, 2.45),
    "right_shoulder_pitch_joint": (-2.8, 2.8),
    "right_shoulder_roll_joint": (-3.0, 0.3),
    "right_shoulder_yaw_joint": (-1.5, 1.5),
    "right_elbow_joint": (-0.1, 2.45),
    "torso_joint": (-0.6, 0.6),
    "knee": (-0.26, 2.05),
    "hip_pitch": (-3.14, 2.53),
    "ankle": (-0.87, 0.52),
}

# Approximate humanoid arm segment lengths (m) - round numbers, not URDF values.
UPPER_ARM = 0.30
FOREARM = 0.30


def right_arm_chain() -> SerialChain:
    """A 4-DOF right-arm chain (shoulder pitch/roll/yaw + elbow) for IK demos.

    Segment lengths are approximate (see module docstring). The zero pose has
    the arm hanging along -y (down) from the right shoulder.
    """
    return SerialChain(
        [
            RevoluteJoint("right_shoulder_pitch_joint", (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -2.8, 2.8),
            RevoluteJoint("right_shoulder_roll_joint", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -3.0, 0.3),
            RevoluteJoint("right_shoulder_yaw_joint", (0.0, 0.0, -UPPER_ARM), (0.0, 0.0, 1.0), -1.5, 1.5),
            RevoluteJoint("right_elbow_joint", (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -0.1, 2.45),
        ],
        ee_offset=(0.0, 0.0, -FOREARM),
    )


def clamp_to_limits(joints: dict) -> dict:
    """Clamp a name->radians dict to the H1 limits, leaving unknown joints as-is."""
    out = {}
    for name, val in joints.items():
        if name in H1_JOINT_LIMITS:
            lo, hi = H1_JOINT_LIMITS[name]
            out[name] = lo if val < lo else hi if val > hi else val
        else:
            out[name] = val
    return out
