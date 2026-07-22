"""Fuse low-rate markerless-pose joint angles with high-rate IMU angular rate.

Markerless pose estimation gives an *absolute* joint angle that never drifts,
but it is noisy, low-rate (camera frame rate), and laggy. A body-worn IMU gives
a *smooth, high-rate* angular velocity, but integrating it drifts. They are
complementary, and a small Kalman filter fuses them into an angle track that is
simultaneously drift-free, low-latency, and smooth - the same complementary
structure used in markerless + inertial motion capture.

Each joint is a constant-velocity Kalman filter with state ``[θ, θ̇]``:

    predict:  x ← F x,  P ← F P Fᵀ + Q        F = [[1, dt], [0, 1]]
    pose:     z = θ,    H = [1, 0]            (absolute angle, low rate, noisy)
    gyro:     z = θ̇,   H = [0, 1]            (joint rate, high rate, smooth)

The process noise ``Q`` is the standard continuous-white-noise-acceleration model
so a single ``accel_noise`` parameter sets how hard the filter is allowed to turn.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


class JointKalman:
    """Constant-velocity Kalman filter for one scalar joint angle (rad)."""

    def __init__(self, accel_noise: float = 40.0, init_angle: float = 0.0):
        self.x = [init_angle, 0.0]                 # [angle, rate]
        self.P = [[1.0, 0.0], [0.0, 1.0]]          # covariance
        self.q_accel = accel_noise * accel_noise   # spectral density of angular accel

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
        # + Q  (continuous white-noise acceleration)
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
