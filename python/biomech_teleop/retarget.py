"""Retarget markerless human pose onto a humanoid's joint space (mirror teleop).

Given one frame of pose landmarks, decompose each arm's direction in the torso
frame into the robot's kinematic order (shoulder pitch -> roll -> yaw, then
elbow), map torso twist and a symmetric squat depth, and clamp everything to the
robot's joint limits. The robot faces the operator, so the mapping is *mirrored*
(your left arm drives its right) - it moves the way your reflection would.

This is the clean-room, library version of the pose->H1 mapping that runs in the
companion web demo. It depends only on :mod:`biomech_teleop.pose_landmarks`,
:mod:`biomech_teleop.linalg`, and the robot model, so it is unit-testable with
synthetic poses and has no camera or rendering dependency.
"""

from __future__ import annotations

import math
from typing import Dict, NamedTuple, Sequence

from . import linalg as la
from . import pose_landmarks as pl
from .pose_landmarks import Landmark, BodyFrame
from .models.h1 import H1_JOINT_LIMITS


class RetargetResult(NamedTuple):
    joints: Dict[str, float]           # H1 joint name -> radians (limit-clamped)
    seen: Dict[str, bool]              # which limb groups were confidently tracked


def _clamp(name: str, value: float) -> float:
    lo, hi = H1_JOINT_LIMITS[name]
    return la.clamp(value, lo, hi)


def _solve_arm(landmarks: Sequence[Landmark], bf: BodyFrame, robot_side: str,
               joints: Dict[str, float], min_vis: float) -> bool:
    """Map one human arm to the robot's shoulder/elbow. Mirror: robot right <- person left."""
    person = "L" if robot_side == "right" else "R"
    idx = {
        "S": getattr(pl, f"{person}_SHOULDER"),
        "E": getattr(pl, f"{person}_ELBOW"),
        "W": getattr(pl, f"{person}_WRIST"),
    }
    if not pl.visible(landmarks, tuple(idx.values()), min_vis):
        return False

    S, E, W = landmarks[idx["S"]], landmarks[idx["E"]], landmarks[idx["W"]]
    u = la.normalize(la.sub((E.x, E.y, E.z), (S.x, S.y, S.z)))  # upper-arm direction

    # torso-frame components; mirror the left/right (x) axis
    dx = la.dot(u, bf.f_hat)
    dy = -la.dot(u, bf.x_hat)
    dz = la.dot(u, bf.y_hat)

    pitch = math.asin(la.clamp(-dx, -1.0, 1.0))
    roll = math.atan2(dy, -dz)

    # elbow flexion from the shoulder-elbow-wrist interior angle
    v1 = la.normalize(la.sub((S.x, S.y, S.z), (E.x, E.y, E.z)))
    v2 = la.normalize(la.sub((W.x, W.y, W.z), (E.x, E.y, E.z)))
    flex = math.pi - math.acos(la.clamp(la.dot(v1, v2), -1.0, 1.0))

    joints[f"{robot_side}_shoulder_pitch_joint"] = _clamp(f"{robot_side}_shoulder_pitch_joint", pitch)
    joints[f"{robot_side}_shoulder_roll_joint"] = _clamp(f"{robot_side}_shoulder_roll_joint", roll)
    joints[f"{robot_side}_shoulder_yaw_joint"] = 0.0  # under-observed from one view; left neutral
    joints[f"{robot_side}_elbow_joint"] = _clamp(f"{robot_side}_elbow_joint", flex * 1.05)
    return True


def retarget_to_h1(landmarks: Sequence[Landmark], min_vis: float = 0.55) -> RetargetResult:
    """Map one frame of 33 pose landmarks to H1 joint targets (radians)."""
    joints: Dict[str, float] = {}
    bf = pl.body_frame(landmarks)

    seen = {
        "right_arm": _solve_arm(landmarks, bf, "right", joints, min_vis),
        "left_arm": _solve_arm(landmarks, bf, "left", joints, min_vis),
        "torso": True,
        "legs": False,
    }

    # torso twist: hip line vs shoulder line about the spine, mirrored
    hip_dir_raw = la.sub((landmarks[pl.L_HIP].x, landmarks[pl.L_HIP].y, landmarks[pl.L_HIP].z),
                         (landmarks[pl.R_HIP].x, landmarks[pl.R_HIP].y, landmarks[pl.R_HIP].z))
    hip_proj = la.sub(hip_dir_raw, la.scale(bf.y_hat, la.dot(hip_dir_raw, bf.y_hat)))
    hip_dir = la.normalize(hip_proj)
    twist = math.atan2(la.dot(la.cross(hip_dir, bf.x_hat), bf.y_hat), la.dot(hip_dir, bf.x_hat))
    joints["torso_joint"] = _clamp("torso_joint", -twist * 0.9)

    # legs: symmetric squat depth from the mean visible knee flexion
    knees = []
    for hip, knee, ankle in ((pl.L_HIP, pl.L_KNEE, pl.L_ANKLE), (pl.R_HIP, pl.R_KNEE, pl.R_ANKLE)):
        if pl.visible(landmarks, (hip, knee, ankle), min_vis):
            a = la.normalize(la.sub((landmarks[hip].x, landmarks[hip].y, landmarks[hip].z),
                                    (landmarks[knee].x, landmarks[knee].y, landmarks[knee].z)))
            b = la.normalize(la.sub((landmarks[ankle].x, landmarks[ankle].y, landmarks[ankle].z),
                                    (landmarks[knee].x, landmarks[knee].y, landmarks[knee].z)))
            knees.append(math.pi - math.acos(la.clamp(la.dot(a, b), -1.0, 1.0)))
    if knees:
        joints["knee"] = _clamp("knee", 0.45 + (sum(knees) / len(knees)) * 0.85)
        seen["legs"] = True

    return RetargetResult(joints=joints, seen=seen)
