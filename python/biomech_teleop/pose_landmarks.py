"""MediaPipe-style pose landmark conventions and body-frame construction.

The 33-landmark topology matches Google MediaPipe Pose, so a real webcam
front-end can feed this library directly, but nothing here depends on
MediaPipe - a ``Landmark`` is just ``(x, y, z, visibility)`` in a metric,
hip-centred world frame. Building an orthonormal *body frame* from the torso
makes every downstream joint mapping invariant to how the camera is tilted or
where the person stands, which is what lets a single view drive a robot or a
goniometer robustly.
"""

from __future__ import annotations

from typing import List, NamedTuple, Sequence, Tuple

from . import linalg as la


class Landmark(NamedTuple):
    x: float
    y: float
    z: float
    visibility: float = 1.0


# MediaPipe pose landmark indices (person's anatomical sides).
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

# Connectivity for drawing / debugging a skeleton overlay.
POSE_CONNECTIONS: List[Tuple[int, int]] = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
]


def _p(lm: Landmark) -> la.Vec3:
    return (lm.x, lm.y, lm.z)


def midpoint(a: Landmark, b: Landmark) -> la.Vec3:
    return ((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2)


def visible(landmarks: Sequence[Landmark], ids: Sequence[int], min_vis: float = 0.55) -> bool:
    return all(landmarks[i].visibility >= min_vis for i in ids)


class BodyFrame(NamedTuple):
    """Right-handed orthonormal torso frame in the pose world coordinates."""
    x_hat: la.Vec3   # across the shoulders, toward the person's left
    y_hat: la.Vec3   # up the spine (hips -> shoulders)
    f_hat: la.Vec3   # out of the chest (forward)
    origin: la.Vec3  # shoulder-centre


def body_frame(landmarks: Sequence[Landmark]) -> BodyFrame:
    """Construct a torso frame from the shoulder and hip landmarks.

    ``y_hat`` runs up the spine; ``x_hat`` is the shoulder line projected
    orthogonal to the spine; ``f_hat = x_hat × y_hat`` points out of the chest.
    Gram-Schmidt keeps the basis orthonormal even when the raw shoulder line is
    not perfectly perpendicular to the spine.
    """
    shoulder_c = midpoint(landmarks[L_SHOULDER], landmarks[R_SHOULDER])
    hip_c = midpoint(landmarks[L_HIP], landmarks[R_HIP])

    y_hat = la.normalize(la.sub(shoulder_c, hip_c))
    x_raw = la.sub(_p(landmarks[L_SHOULDER]), _p(landmarks[R_SHOULDER]))
    x_proj = la.sub(x_raw, la.scale(y_hat, la.dot(x_raw, y_hat)))
    x_hat = la.normalize(x_proj)
    f_hat = la.normalize(la.cross(x_hat, y_hat))
    return BodyFrame(x_hat, y_hat, f_hat, shoulder_c)
