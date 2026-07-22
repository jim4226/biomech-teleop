"""Normative sagittal-plane joint kinematics for one gait cycle.

These are the canonical normal-gait descriptors reported in the clinical gait
literature, reproduced here as a compact *normative reference* (mean +/- 1 SD),
NOT measured from any one subject:

    Perry J, Burnfield JM. "Gait Analysis: Normal and Pathological Function,"
    2nd ed., SLACK, 2010.
    Winter DA. "Biomechanics and Motor Control of Human Movement," 4th ed.,
    Wiley, 2009.

Convention: flexion / dorsiflexion positive, degrees. 51 samples at 2% gait-cycle
intervals (0..100%), heel strike to next heel strike; toe-off ~62%. Any on-screen
use must credit the sources and label the data as normative, not subject-specific.
Retargeting a robot to these angles is kinematic playback only.
"""

from __future__ import annotations

import math
from typing import Dict, List, NamedTuple

GAIT_SAMPLES = 51
GAIT_TOE_OFF = 0.62
CITATION = "Normative sagittal kinematics after Perry & Burnfield (2010) and Winter (2009), mean ± 1 SD"


class GaitCurve(NamedTuple):
    mean: List[float]
    sd: List[float]


NORMATIVE_GAIT: Dict[str, GaitCurve] = {
    "hip": GaitCurve(
        mean=[30.0, 29.1, 28.2, 27.2, 26.2, 25.0, 23.4, 21.4, 19.2, 17.0, 15.0, 13.1,
              11.3, 9.6, 7.8, 6.0, 4.1, 2.2, 0.3, -1.4, -3.0, -4.5, -6.1, -7.6, -8.6,
              -9.0, -8.8, -8.3, -7.3, -4.3, -1.0, 1.8, 4.7, 7.6, 10.3, 13.0, 15.6, 18.2,
              20.7, 23.0, 25.0, 26.9, 28.7, 30.4, 31.6, 32.0, 31.9, 31.5, 31.0, 30.5, 30.0],
        sd=[5.0, 5.0, 4.9, 4.9, 4.8, 4.8, 4.8, 4.7, 4.7, 4.6, 4.6, 4.6, 4.5, 4.5, 4.5,
            4.5, 4.5, 4.5, 4.6, 4.6, 4.7, 4.8, 4.8, 4.9, 4.9, 5.0, 5.0, 5.1, 5.1, 5.2,
            5.3, 5.3, 5.4, 5.4, 5.4, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.4, 5.4, 5.3, 5.3,
            5.2, 5.2, 5.1, 5.1, 5.0, 5.0],
    ),
    "knee": GaitCurve(
        mean=[4.0, 6.0, 8.1, 10.1, 12.0, 14.1, 16.3, 17.8, 17.9, 17.1, 15.7, 14.1, 12.6,
              11.4, 10.1, 8.7, 7.3, 6.0, 5.0, 4.3, 4.0, 4.1, 4.4, 4.8, 5.4, 6.0, 7.0, 8.8,
              11.1, 14.0, 19.1, 26.7, 34.6, 41.3, 48.5, 55.2, 59.4, 59.7, 57.5, 53.9, 50.0,
              45.1, 38.8, 32.0, 26.0, 20.5, 15.1, 10.6, 7.8, 5.8, 4.0],
        sd=[4.0, 4.1, 4.3, 4.5, 4.7, 4.8, 4.9, 5.0, 5.0, 5.0, 4.9, 4.9, 4.9, 4.8, 4.7,
            4.7, 4.6, 4.6, 4.5, 4.5, 4.5, 4.5, 4.7, 4.9, 5.1, 5.4, 5.7, 6.1, 6.4, 6.8,
            7.1, 7.4, 7.6, 7.8, 8.0, 8.0, 8.0, 7.9, 7.8, 7.6, 7.5, 7.3, 7.1, 6.9, 6.6,
            6.2, 5.8, 5.3, 4.9, 4.4, 4.0],
    ),
    "ankle": GaitCurve(
        mean=[0.0, -1.2, -2.5, -3.6, -4.0, -3.7, -3.1, -2.4, -1.6, -0.8, 0.1, 1.2, 2.2,
              3.2, 4.2, 5.0, 5.8, 6.7, 7.6, 8.4, 9.1, 9.7, 10.0, 9.9, 9.3, 8.3, 7.0, 4.8,
              1.2, -3.0, -10.1, -15.0, -14.7, -14.0, -13.0, -11.0, -7.9, -5.0, -3.3, -1.8,
              -0.6, 0.4, 0.9, 0.9, 0.6, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
        sd=[3.0, 3.0, 3.1, 3.1, 3.2, 3.2, 3.2, 3.3, 3.3, 3.3, 3.4, 3.4, 3.4, 3.5, 3.5,
            3.6, 3.6, 3.7, 3.7, 3.8, 3.8, 3.9, 4.0, 4.0, 4.2, 4.4, 4.6, 4.9, 5.1, 5.3,
            5.5, 5.5, 5.5, 5.4, 5.2, 5.0, 4.8, 4.6, 4.3, 4.2, 4.0, 3.9, 3.8, 3.7, 3.6,
            3.5, 3.4, 3.3, 3.2, 3.1, 3.0],
    ),
}


def _catmull_rom(arr: List[float], phase: float) -> float:
    """Cyclic Catmull-Rom interpolation of a normative curve at phase in [0,1)."""
    n = len(arr)
    x = ((phase % 1.0) + 1.0) % 1.0 * (n - 1)
    i = int(math.floor(x))
    t = x - i
    p0 = arr[(i - 1) % n]
    p1 = arr[i % n]
    p2 = arr[(i + 1) % n]
    p3 = arr[(i + 2) % n]
    return 0.5 * (
        2 * p1
        + (-p0 + p2) * t
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
        + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t
    )


def sample(joint: str, phase: float) -> float:
    """Mean normative angle (deg) for hip/knee/ankle at gait-cycle phase in [0,1)."""
    return _catmull_rom(NORMATIVE_GAIT[joint].mean, phase)


def sample_band(joint: str, phase: float) -> tuple:
    """(mean, sd) in degrees at gait-cycle phase."""
    c = NORMATIVE_GAIT[joint]
    return _catmull_rom(c.mean, phase), _catmull_rom(c.sd, phase)


# Sign map from clinical convention to the H1 URDF leg (matches the web demo's
# grounded stance): knee flexion -> +knee, hip flexion -> -hip_pitch,
# ankle dorsiflexion -> -ankle. Kinematic playback only.
_H1_LEG_LIMITS = {"knee": (-0.26, 2.05), "hip_pitch": (-3.14, 2.53), "ankle": (-0.87, 0.52)}


def h1_leg_targets(phase: float) -> Dict[str, float]:
    """Per-leg H1 joint targets (rad) at gait-cycle phase, plus source degrees."""
    hip = sample("hip", phase)
    knee = sample("knee", phase)
    ankle = sample("ankle", phase)

    def clamp(v, lohi):
        lo, hi = lohi
        return lo if v < lo else hi if v > hi else v

    return {
        "hip_pitch": clamp(-math.radians(hip), _H1_LEG_LIMITS["hip_pitch"]),
        "knee": clamp(math.radians(knee), _H1_LEG_LIMITS["knee"]),
        "ankle": clamp(-math.radians(ankle), _H1_LEG_LIMITS["ankle"]),
    }
