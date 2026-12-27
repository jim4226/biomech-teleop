"""Causal knee estimates on the synthetic generator's synchronized sample grid.

Only observations are accepted here. Reference angles belong in the scorer.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Optional

from biomech_teleop.pose_imu_fusion import JointKalman, RateBiasFilter


class Estimate(NamedTuple):
    pose: Optional[float]           # Only present at a valid camera frame
    held: Optional[float]           # Last valid pose
    complementary: Optional[float]  # Integrate rates and correct at each pose
    fused: Optional[float]          # Library's constant-velocity Kalman filter
    corrected: Optional[float]      # Angle and constant rate offset


def replay(times, rates, pose_times, poses):
    """Yield one row per IMU tick. No angle is reported until a pose arrives.

    Samples must be in seconds, radians and rad/s, with pose times drawn from
    the IMU grid. A missing pose may be omitted or represented by None.
    """
    if len(times) != len(rates) or len(poses) != len(pose_times):
        raise ValueError("Mismatched timestamps and observations")
    if any(not math.isfinite(t) for t in pose_times) or any(
            b <= a for a, b in zip(pose_times, pose_times[1:])):
        raise ValueError("Pose timestamps must be finite and increasing")
    previous = previous_rate = None
    held = complementary = kf = corrected = None
    index = 0
    for t, rate in zip(times, rates):
        if not math.isfinite(t) or not math.isfinite(rate) or (previous is not None and t <= previous):
            raise ValueError("Need finite rates and strictly increasing IMU timestamps")
        pose = None
        if index < len(pose_times):
            if pose_times[index] < t:
                raise ValueError("Pose time outside the IMU grid")
            if pose_times[index] == t:
                pose = poses[index]
                index += 1
                if pose is not None and not math.isfinite(pose):
                    raise ValueError("Use None for missing poses")
        if kf is not None:
            dt = t - previous
            kf.predict(dt)
            average_rate = 0.5 * (previous_rate + rate)
            complementary += average_rate * dt
            corrected.predict(average_rate, dt)
            if pose is not None:
                corrected.update_angle(pose)
        elif pose is not None:
            kf = JointKalman(accel_noise=80.0, init_angle=pose)
            complementary = pose
            corrected = RateBiasFilter(pose)
        if kf is not None:
            kf.update_rate(rate, noise=0.05)
            if pose is not None:
                held = pose
                kf.update_angle(pose, noise=math.radians(3.0))
                # Fixed 10% correction, unchanged across seeds and stress tests.
                complementary += 0.1 * (pose - complementary)
        previous, previous_rate = t, rate
        yield Estimate(pose, held, complementary, None if kf is None else kf.angle,
                       None if corrected is None else corrected.angle)
    if index != len(pose_times):
        raise ValueError("Pose time outside the IMU grid")
