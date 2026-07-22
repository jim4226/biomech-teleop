"""Markerless clinical goniometry: joint flexion angles from pose landmarks.

A goniometer measures a joint's angle. Three landmarks (proximal, joint, distal)
define a flexion angle - straight limb = 0 deg, fully bent = large - and a single
camera can resolve the sagittal knee and elbow flexion most defensibly. This is
the measurement primitive behind the markerless range-of-motion readout in the
companion web demo, and it connects directly to the author's published work on
knee proprioception and repetitive-task biomechanics.

The tracker also reports the running 1σ repeatability (the instrument's noise
floor) and the session peak range of motion, so a reading comes with an honest
error bar rather than a bare number.
"""

from __future__ import annotations

import math
from typing import Deque, List, NamedTuple, Optional, Sequence
from collections import deque

from . import linalg as la
from . import pose_landmarks as pl
from .pose_landmarks import Landmark


def flexion_deg(a: Landmark, b: Landmark, c: Landmark) -> float:
    """Flexion at joint ``b`` (deg): 0 for a straight limb, up toward 180."""
    u = la.normalize(la.sub((a.x, a.y, a.z), (b.x, b.y, b.z)))
    v = la.normalize(la.sub((c.x, c.y, c.z), (b.x, b.y, b.z)))
    interior = math.acos(la.clamp(la.dot(u, v), -1.0, 1.0))
    return math.degrees(math.pi - interior)


class ClinicalAngles(NamedTuple):
    knee_l: Optional[float]
    knee_r: Optional[float]
    elbow_l: Optional[float]
    elbow_r: Optional[float]


def clinical_angles(landmarks: Sequence[Landmark], min_vis: float = 0.55) -> ClinicalAngles:
    def flex(a: int, b: int, c: int) -> Optional[float]:
        if not pl.visible(landmarks, (a, b, c), min_vis):
            return None
        return flexion_deg(landmarks[a], landmarks[b], landmarks[c])

    return ClinicalAngles(
        knee_l=flex(pl.L_HIP, pl.L_KNEE, pl.L_ANKLE),
        knee_r=flex(pl.R_HIP, pl.R_KNEE, pl.R_ANKLE),
        elbow_l=flex(pl.L_SHOULDER, pl.L_ELBOW, pl.L_WRIST),
        elbow_r=flex(pl.R_SHOULDER, pl.R_ELBOW, pl.R_WRIST),
    )


def _bilateral_mean(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is not None and b is not None:
        return 0.5 * (a + b)
    return a if a is not None else b


class GoniometryReading(NamedTuple):
    knee: Optional[float]
    elbow: Optional[float]
    knee_noise: float   # 1σ over the recent window (deg)
    elbow_noise: float
    knee_peak: float    # session peak flexion (deg)
    elbow_peak: float


class GoniometryTracker:
    """Rolling knee/elbow flexion with a live noise floor and peak ROM."""

    def __init__(self, window: int = 30):
        self._knee: Deque[float] = deque(maxlen=window)
        self._elbow: Deque[float] = deque(maxlen=window)
        self._knee_peak = 0.0
        self._elbow_peak = 0.0

    @staticmethod
    def _std(xs: Sequence[float]) -> float:
        if len(xs) < 3:
            return 0.0
        m = sum(xs) / len(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))

    def update(self, landmarks: Sequence[Landmark]) -> GoniometryReading:
        ca = clinical_angles(landmarks)
        knee = _bilateral_mean(ca.knee_l, ca.knee_r)
        elbow = _bilateral_mean(ca.elbow_l, ca.elbow_r)
        if knee is not None:
            self._knee.append(knee)
            self._knee_peak = max(self._knee_peak, knee)
        if elbow is not None:
            self._elbow.append(elbow)
            self._elbow_peak = max(self._elbow_peak, elbow)
        return GoniometryReading(
            knee=knee,
            elbow=elbow,
            knee_noise=self._std(self._knee),
            elbow_noise=self._std(self._elbow),
            knee_peak=self._knee_peak,
            elbow_peak=self._elbow_peak,
        )
