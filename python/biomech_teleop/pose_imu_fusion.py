"""Fuse low-rate markerless-pose joint angles with high-rate IMU angular rate.

Pose provides a noisy absolute angle. Integrating a high-rate IMU signal
can bridge camera gaps but accumulates offset errors. JointKalman estimates
angle and rate. RateBiasFilter provides a separate option when the rate
measurement has a near-constant offset. InnovationResetFilter is an opt-in
experiment for persistent disagreement after a change. See docs/benchmark.md
and docs/recovery.md for cases where each model falls short.

JointKalman is a constant-velocity Kalman filter with state ``[θ, θ̇]``:

    predict:  x ← F x,  P ← F P Fᵀ + Q        F = [[1, dt], [0, 1]]
    pose:     z = θ,    H = [1, 0]            (absolute angle, low rate, noisy)
    gyro:     z = θ̇,   H = [0, 1]            (joint rate, high rate, smooth)

In the discrete acceleration model, ``accel_noise`` sets how strongly
angular velocity is allowed to change over an interval.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple


class JointKalman:
    """Constant-velocity Kalman filter for one scalar joint angle (rad)."""

    def __init__(self, accel_noise: float = 40.0, init_angle: float = 0.0):
        self.x = [init_angle, 0.0]                 # [angle, rate]
        self.P = [[1.0, 0.0], [0.0, 1.0]]          # covariance
        self.q_accel = accel_noise * accel_noise   # per-interval acceleration variance

    def predict(self, dt: float) -> None:
        if dt <= 0.0:
            return
        a, w = self.x
        # x = F x
        self.x = [a + w * dt, w]
        p = self.P
        # P = F P Fᵀ
        p00 = p[0][0] + dt * (p[1][0] + p[0][1]) + dt * dt * p[1][1]
        p01 = p[0][1] + dt * p[1][1]
        p10 = p[1][0] + dt * p[1][1]
        p11 = p[1][1]
        # + Q  (one independent acceleration disturbance per interval)
        q = self.q_accel
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        self.P = [
            [p00 + 0.25 * dt4 * q, p01 + 0.5 * dt3 * q],
            [p10 + 0.5 * dt3 * q, p11 + dt2 * q],
        ]

    def _update(self, z: float, h: Sequence[float], r: float) -> None:
        px = self.P
        # y = z - H x
        y = z - (h[0] * self.x[0] + h[1] * self.x[1])
        # S = H P Hᵀ + r
        HP = [h[0] * px[0][0] + h[1] * px[1][0], h[0] * px[0][1] + h[1] * px[1][1]]
        s = HP[0] * h[0] + HP[1] * h[1] + r
        # K = P Hᵀ / S
        PHt = [px[0][0] * h[0] + px[0][1] * h[1], px[1][0] * h[0] + px[1][1] * h[1]]
        k = [PHt[0] / s, PHt[1] / s]
        # x = x + K y
        self.x = [self.x[0] + k[0] * y, self.x[1] + k[1] * y]
        # Joseph form: P = (I - K H) P (I - K H)ᵀ + K r Kᵀ
        a = [[1 - k[0] * h[0], -k[0] * h[1]], [-k[1] * h[0], 1 - k[1] * h[1]]]
        ap = [
            [a[0][0] * px[0][0] + a[0][1] * px[1][0], a[0][0] * px[0][1] + a[0][1] * px[1][1]],
            [a[1][0] * px[0][0] + a[1][1] * px[1][0], a[1][0] * px[0][1] + a[1][1] * px[1][1]],
        ]
        apat = [
            [ap[0][0] * a[0][0] + ap[0][1] * a[0][1], ap[0][0] * a[1][0] + ap[0][1] * a[1][1]],
            [ap[1][0] * a[0][0] + ap[1][1] * a[0][1], ap[1][0] * a[1][0] + ap[1][1] * a[1][1]],
        ]
        self.P = [
            [apat[0][0] + k[0] * r * k[0], apat[0][1] + k[0] * r * k[1]],
            [apat[1][0] + k[1] * r * k[0], apat[1][1] + k[1] * r * k[1]],
        ]

    def update_angle(self, angle: float, noise: float = 0.05) -> None:
        """Fuse a pose-derived absolute angle (rad)."""
        self._update(angle, (1.0, 0.0), noise * noise)

    def update_rate(self, rate: float, noise: float = 0.02) -> None:
        """Fuse an IMU-derived joint angular rate (rad/s)."""
        self._update(rate, (0.0, 1.0), noise * noise)

    @property
    def angle(self) -> float:
        return self.x[0]

    @property
    def rate(self) -> float:
        return self.x[1]


class RateBiasFilter:
    """Estimate an unwrapped angle (rad) and a constant rate offset (rad/s).

    Initialize once from a valid pose. Predict with the measured average
    angular rate over each elapsed interval. Call update_angle only if an
    absolute pose was observed at the end of that interval.

    Noise parameters are standard deviations. rate_noise describes the
    interval rate measurement and bias_std is initial uncertainty about a
    zero-mean constant bias. An abrupt change of bias violates this model.
    """

    def __init__(self, init_angle: float, *, angle_noise: float = math.radians(3),
                 rate_noise: float = 0.05, bias_std: float = 0.05):
        if not math.isfinite(init_angle):
            raise ValueError("A finite initial pose is required")
        if any(not math.isfinite(s) or s <= 0 for s in (angle_noise, rate_noise, bias_std)):
            raise ValueError("Noise standard deviations must be finite and positive")
        self.angle = init_angle
        self.bias = 0.0
        self._pose_var = angle_noise ** 2
        self._rate_var = rate_noise ** 2
        # A symmetric two-state covariance needs only three entries.
        self._aa, self._ab, self._bb = self._pose_var, 0.0, bias_std ** 2

    def predict(self, rate: float, dt: float) -> None:
        """Advance through dt seconds. Positive bias means a high reading."""
        if not math.isfinite(rate) or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Rate must be finite and dt must be finite and positive")
        self.angle += (rate - self.bias) * dt
        # F = [[1, -dt], [0, 1]]. Only the rate measurement adds noise.
        self._aa += dt * (dt * (self._bb + self._rate_var) - 2 * self._ab)
        self._ab -= dt * self._bb

    def normalized_innovation(self, angle: float) -> float:
        """Return a signed pose residual in predicted standard deviations.

        Call before update_angle. This query leaves the state unchanged.
        """
        if not math.isfinite(angle):
            raise ValueError("A finite pose is required")
        return (angle - self.angle) / math.sqrt(self._aa + self._pose_var)

    def update_angle(self, angle: float) -> None:
        """Use the angle residual to correct both angle and rate bias."""
        if not math.isfinite(angle):
            raise ValueError("A finite pose is required")
        innovation = angle - self.angle
        variance = self._aa + self._pose_var
        ka, kb = self._aa / variance, self._ab / variance
        self.angle += ka * innovation
        self.bias += kb * innovation
        # Scalar measurement update, avoiding subtraction for the small
        # posterior angle variance after a long camera gap.
        self._bb -= kb * self._ab
        self._aa, self._ab = ka * self._pose_var, kb * self._pose_var


class InnovationResetFilter:
    """Opt-in angle and rate-bias estimator with a short-history fallback.

    Check disjoint blocks of eight observed poses following initialization.
    Sustained signed disagreement promotes the filter started on the block's
    first pose. A consistent camera error can also trigger this heuristic.
    Prediction alone can never detect a change. See docs/recovery-protocol.md.
    """

    BLOCK_SIZE = 8
    THRESHOLD = 3.5

    def __init__(self, init_angle: float, *, angle_noise: float = math.radians(3),
                 rate_noise: float = 0.05, bias_std: float = 0.05):
        self._noise = dict(angle_noise=angle_noise, rate_noise=rate_noise, bias_std=bias_std)
        self._active = RateBiasFilter(init_angle, **self._noise)
        self._recent = None
        self._count = 0
        self._total = 0.0

    @property
    def angle(self) -> float:
        return self._active.angle

    @property
    def bias(self) -> float:
        return self._active.bias

    def predict(self, rate: float, dt: float) -> None:
        """Propagate both histories using the same interval mean rate."""
        self._active.predict(rate, dt)
        if self._recent is not None:
            self._recent.predict(rate, dt)

    def update_angle(self, angle: float) -> bool:
        """Assimilate one observed angle. Return True only on a restart."""
        self._total += self._active.normalized_innovation(angle)
        self._active.update_angle(angle)
        if self._recent is None:
            self._recent = RateBiasFilter(angle, **self._noise)
        else:
            self._recent.update_angle(angle)
        self._count += 1
        if self._count < self.BLOCK_SIZE:
            return False

        restart = abs(self._total) / math.sqrt(self.BLOCK_SIZE) >= self.THRESHOLD
        if restart:
            self._active = self._recent
        self._recent = None
        self._count = 0
        self._total = 0.0
        return restart


class MultiJointFusion:
    """Fuse a set of named joints from asynchronous pose and IMU streams."""

    def __init__(self, joint_names: Sequence[str], accel_noise: float = 40.0):
        self.filters: Dict[str, JointKalman] = {n: JointKalman(accel_noise) for n in joint_names}

    def predict(self, dt: float) -> None:
        for f in self.filters.values():
            f.predict(dt)

    def update_angles(self, angles: Dict[str, float], noise: float = 0.05) -> None:
        for n, a in angles.items():
            if n in self.filters:
                self.filters[n].update_angle(a, noise)

    def update_rates(self, rates: Dict[str, float], noise: float = 0.02) -> None:
        for n, r in rates.items():
            if n in self.filters:
                self.filters[n].update_rate(r, noise)

    def angles(self) -> Dict[str, float]:
        return {n: f.angle for n, f in self.filters.items()}

    def rates(self) -> Dict[str, float]:
        return {n: f.rate for n, f in self.filters.items()}
