"""Multiplicative Extended Kalman Filter (MEKF) for IMU orientation.

This is a textbook attitude estimator of the kind that runs on quadrotors,
AHRS boards, and the wearable IMUs used in markerless / IMU motion capture. It
fuses a high-rate gyroscope (drifts) with a low-rate gravity reference from the
accelerometer (noisy, but absolute) and, optionally, a heading reference, and
it estimates the slowly-varying gyroscope bias online.

Why *multiplicative*
--------------------
A unit quaternion has three degrees of freedom carried in four numbers, so a
naive additive EKF on ``(w, x, y, z)`` fights the ``|q| = 1`` constraint and its
4x4 covariance is singular. The MEKF instead keeps a **nominal** quaternion and
runs the Kalman math on a minimal 3-parameter *error rotation* about it, so the
covariance is a well-conditioned 6x6 over ``[δθ (3), δbias (3)]``. The error is
folded back into the nominal quaternion multiplicatively after each update and
then reset to zero.

State
-----
* ``q``    - nominal orientation, body -> world (unit quaternion)
* ``bias`` - gyroscope bias, rad/s (body frame)
* ``P``    - 6x6 error covariance over ``[δθ, δbias]``

Error convention: ``q_true = q_nominal ⊗ exp(½ δθ)`` (body/right-side error), which
gives the clean measurement Jacobian ``H_θ = [h_nominal]_×``.

Frames
------
World is z-up. A stationary accelerometer reads the specific force ``+g ẑ``
(it senses the normal force opposing gravity), so the predicted, normalized
accelerometer direction in the body frame is ``R(q)ᵀ ẑ``.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

from . import linalg as la


def skew(v: Sequence[float]) -> la.Mat:
    """Skew-symmetric cross-product matrix ``[v]_×`` such that ``[v]_× w = v × w``."""
    return [
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ]


def _rt_col(q: la.Quat) -> la.Mat:
    """``R(q)ᵀ`` as a 3x3 matrix (world -> body)."""
    return la.transpose(la.q_to_matrix(q))


class ImuEkf:
    """Quaternion MEKF fusing gyro + accelerometer (+ optional heading)."""

    def __init__(
        self,
        gyro_noise: float = 0.01,          # rad/s /sqrt(Hz), gyro white noise
        gyro_bias_noise: float = 1e-4,     # rad/s /sqrt(Hz), bias random walk
        accel_noise: float = 0.5,          # normalized accel direction noise (1σ)
        gravity: float = 9.81,
        init_att_sigma: float = 0.3,       # rad, initial attitude uncertainty
        init_bias_sigma: float = 0.05,     # rad/s, initial bias uncertainty
    ) -> None:
        self.q: la.Quat = la.QUAT_IDENTITY
        self.bias: List[float] = [0.0, 0.0, 0.0]
        self.gravity = gravity
        self._gn2 = gyro_noise * gyro_noise
        self._bn2 = gyro_bias_noise * gyro_bias_noise
        self._an2 = accel_noise * accel_noise
        # 6x6 covariance: [δθ(3), δbias(3)]
        self.P: la.Mat = la.zeros(6, 6)
        for i in range(3):
            self.P[i][i] = init_att_sigma * init_att_sigma
            self.P[i + 3][i + 3] = init_bias_sigma * init_bias_sigma

    # -- initialization -----------------------------------------------------

    def init_from_accel(self, accel: Sequence[float]) -> None:
        """Seed roll/pitch from a single gravity reading (yaw left at 0)."""
        a = la.normalize(accel)
        if la.norm(a) == 0.0:
            return
        # world up expressed in body is exactly the normalized accel at rest;
        # rotate body-up onto it to get an initial body->world orientation.
        self.q = la.q_conj(la.q_from_two_vectors((0.0, 0.0, 1.0), a))

    # -- prediction ---------------------------------------------------------

    def predict(self, gyro: Sequence[float], dt: float) -> None:
        """Propagate with a gyro sample (rad/s) over ``dt`` seconds."""
        if dt <= 0.0:
            return
        omega = la.sub(gyro, self.bias)  # bias-corrected body rate

        # nominal quaternion integration: q_{k+1} = q_k ⊗ exp(ω dt)
        self.q = la.q_normalize(la.q_mul(self.q, la.q_from_rotvec(la.scale(omega, dt))))

        # error-state transition F (6x6), first order:
        #   δθ̇ = -[ω]_× δθ - δbias ;  δbiaṡ = 0
        F = la.eye(6)
        wx = skew(omega)
        for i in range(3):
            for j in range(3):
                F[i][j] -= wx[i][j] * dt
                F[i][j + 3] = -dt if i == j else 0.0

        self.P = la.mat_add(la.mat_mul(la.mat_mul(F, self.P), la.transpose(F)), self._Qd(dt))
        self.P = la.symmetrize(self.P)

    def _Qd(self, dt: float) -> la.Mat:
        Q = la.zeros(6, 6)
        for i in range(3):
            Q[i][i] = self._gn2 * dt            # attitude process noise
            Q[i + 3][i + 3] = self._bn2 * dt    # bias random walk
        return Q

    # -- measurement updates ------------------------------------------------

    def update_accel(self, accel: Sequence[float]) -> None:
        """Correct roll/pitch from the gravity direction.

        The accelerometer only fixes the two tilt DOF - yaw stays unobservable
        from gravity alone. Measurement noise is inflated when the specific
        force magnitude departs from ``g`` (i.e. during dynamic motion), so
        acceleration transients don't get mistaken for a tilt.
        """
        mag = la.norm(accel)
        if mag < 1e-6:
            return
        z = la.scale(accel, 1.0 / mag)                 # measured up-direction, body
        h = la.mat_vec(_rt_col(self.q), (0.0, 0.0, 1.0))  # predicted up-direction, body

        # adaptive inflation: (|a|/g - 1)² grows the noise during motion
        disturbance = (mag / self.gravity - 1.0) ** 2
        r = self._an2 * (1.0 + 25.0 * disturbance)
        R = [[r if i == j else 0.0 for j in range(3)] for i in range(3)]

        H = [[0.0] * 6 for _ in range(3)]
        hx = skew(h)
        for i in range(3):
            for j in range(3):
                H[i][j] = hx[i][j]     # ∂h/∂δθ = [h]_× ; ∂h/∂δbias = 0
        self._apply_update(la.sub(z, h), H, R)

    def update_heading(self, reference_body: Sequence[float], reference_world: Sequence[float]) -> None:
        """Correct yaw from any known world-frame direction (e.g. magnetometer).

        ``reference_body`` is the measured direction in the body frame;
        ``reference_world`` is where that direction points in the world frame.
        """
        zb = la.normalize(reference_body)
        h = la.mat_vec(_rt_col(self.q), la.normalize(reference_world))
        R = [[self._an2 if i == j else 0.0 for j in range(3)] for i in range(3)]
        H = [[0.0] * 6 for _ in range(3)]
        hx = skew(h)
        for i in range(3):
            for j in range(3):
                H[i][j] = hx[i][j]
        self._apply_update(la.sub(zb, h), H, R)

    def _apply_update(self, y: Sequence[float], H: la.Mat, R: la.Mat) -> None:
        Ht = la.transpose(H)
        S = la.mat_add(la.mat_mul(la.mat_mul(H, self.P), Ht), R)      # 3x3 innovation cov
        K = la.mat_mul(la.mat_mul(self.P, Ht), la.inverse(S))        # 6x3 gain
        dx = la.mat_vec(K, y)                                        # 6 error state

        # inject error into nominal state
        self.q = la.q_normalize(la.q_mul(self.q, la.q_from_rotvec(dx[0:3])))
        self.bias = [self.bias[i] + dx[3 + i] for i in range(3)]

        # Joseph-form covariance update (stays symmetric positive-definite)
        KH = la.mat_mul(K, H)
        ImKH = la.mat_sub(la.eye(6), KH)
        self.P = la.mat_add(
            la.mat_mul(la.mat_mul(ImKH, self.P), la.transpose(ImKH)),
            la.mat_mul(la.mat_mul(K, R), la.transpose(K)),
        )
        self.P = la.symmetrize(self.P)

    # -- readouts -----------------------------------------------------------

    @property
    def orientation(self) -> la.Quat:
        return self.q

    def euler_rpy(self) -> tuple:
        """Roll, pitch, yaw (rad), ZYX / aerospace convention."""
        w, x, y, z = self.q
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        sp = 2 * (w * y - z * x)
        pitch = math.asin(la.clamp(sp, -1.0, 1.0))
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return (roll, pitch, yaw)

    def attitude_sigma(self) -> float:
        """1σ attitude uncertainty (rad), the trace of the attitude block."""
        return math.sqrt(max(0.0, self.P[0][0] + self.P[1][1] + self.P[2][2]))
