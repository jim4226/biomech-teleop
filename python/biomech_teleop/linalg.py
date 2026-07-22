"""Dependency-free linear algebra: 3-vectors, Hamilton quaternions, dense matrices.

The whole library is built on the standard library only (``math``), so it runs
anywhere a Python interpreter does - no numpy, no build step. The primitives
here are deliberately small and explicit because the filters downstream
(``imu_ekf``, ``pose_imu_fusion``) need to be auditable line by line.

Conventions
-----------
* Vectors are plain ``tuple``/``list`` of three ``float``.
* Quaternions are Hamilton, scalar-first ``(w, x, y, z)``, and represent an
  **active** rotation that takes a vector expressed in the body frame to the
  world frame: ``v_world = q * v_body * q_conj``.
* Matrices are row-major ``list[list[float]]``.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Vec3 = Tuple[float, float, float]

# --------------------------------------------------------------------------
# 3-vector helpers
# --------------------------------------------------------------------------


def add(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a: Sequence[float], s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def norm(a: Sequence[float]) -> float:
    return math.sqrt(dot(a, a))


def normalize(a: Sequence[float], eps: float = 1e-12) -> Vec3:
    n = norm(a)
    if n < eps:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


# --------------------------------------------------------------------------
# Quaternion (Hamilton, scalar-first, unit = rotation)
# --------------------------------------------------------------------------

Quat = Tuple[float, float, float, float]

QUAT_IDENTITY: Quat = (1.0, 0.0, 0.0, 0.0)


def q_mul(a: Quat, b: Quat) -> Quat:
    """Hamilton product ``a ⊗ b`` (apply b first, then a, in the active sense)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def q_conj(q: Quat) -> Quat:
    return (q[0], -q[1], -q[2], -q[3])


def q_norm(q: Quat) -> float:
    return math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])


def q_normalize(q: Quat, eps: float = 1e-12) -> Quat:
    n = q_norm(q)
    if n < eps:
        return QUAT_IDENTITY
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def q_from_axis_angle(axis: Sequence[float], angle: float) -> Quat:
    ax = normalize(axis)
    h = 0.5 * angle
    s = math.sin(h)
    return (math.cos(h), ax[0] * s, ax[1] * s, ax[2] * s)


def q_from_rotvec(rotvec: Sequence[float]) -> Quat:
    """Exponential map: a rotation vector (axis * angle, rad) -> unit quaternion.

    Uses the small-angle Taylor expansion near zero so the map is smooth and
    numerically safe at the origin - the common case for EKF error states.
    """
    theta = norm(rotvec)
    if theta < 1e-8:
        # cos(θ/2) ≈ 1 - θ²/8 ; sinc(θ/2)/2 ≈ 1/2 - θ²/48
        s = 0.5 - theta * theta / 48.0
        return q_normalize((1.0 - theta * theta / 8.0, rotvec[0] * s, rotvec[1] * s, rotvec[2] * s))
    h = 0.5 * theta
    s = math.sin(h) / theta
    return (math.cos(h), rotvec[0] * s, rotvec[1] * s, rotvec[2] * s)


def q_to_rotvec(q: Quat) -> Vec3:
    """Logarithm map: unit quaternion -> rotation vector (axis * angle)."""
    q = q_normalize(q)
    w = clamp(q[0], -1.0, 1.0)
    v = (q[1], q[2], q[3])
    vn = norm(v)
    if vn < 1e-8:
        return (0.0, 0.0, 0.0)
    angle = 2.0 * math.atan2(vn, w)
    # keep the shortest rotation (|angle| <= pi)
    if angle > math.pi:
        angle -= 2.0 * math.pi
    return scale(v, angle / vn)


def q_rotate(q: Quat, v: Sequence[float]) -> Vec3:
    """Rotate vector ``v`` (body frame) into the world frame: ``q v q*``."""
    qv: Quat = (0.0, v[0], v[1], v[2])
    r = q_mul(q_mul(q, qv), q_conj(q))
    return (r[1], r[2], r[3])


def q_to_matrix(q: Quat) -> List[List[float]]:
    """3x3 rotation matrix (body->world) from a unit quaternion."""
    w, x, y, z = q_normalize(q)
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]


def q_from_two_vectors(a: Sequence[float], b: Sequence[float]) -> Quat:
    """Shortest-arc quaternion rotating unit-ish vector ``a`` onto ``b``."""
    an, bn = normalize(a), normalize(b)
    d = clamp(dot(an, bn), -1.0, 1.0)
    if d >= 1.0 - 1e-9:
        return QUAT_IDENTITY
    if d <= -1.0 + 1e-9:
        # 180 deg: rotate about any axis orthogonal to a
        axis = cross((1.0, 0.0, 0.0), an)
        if norm(axis) < 1e-6:
            axis = cross((0.0, 1.0, 0.0), an)
        return q_from_axis_angle(axis, math.pi)
    axis = cross(an, bn)
    return q_normalize((1.0 + d, axis[0], axis[1], axis[2]))


def q_angle_between(a: Quat, b: Quat) -> float:
    """Geodesic angle (rad) between two orientations, in [0, pi]."""
    return norm(q_to_rotvec(q_mul(q_conj(a), b)))


# --------------------------------------------------------------------------
# Dense matrix (row-major); small-N Gauss-Jordan for the EKF covariance math
# --------------------------------------------------------------------------

Mat = List[List[float]]


def zeros(rows: int, cols: int) -> Mat:
    return [[0.0] * cols for _ in range(rows)]


def eye(n: int, s: float = 1.0) -> Mat:
    m = zeros(n, n)
    for i in range(n):
        m[i][i] = s
    return m


def mat_mul(a: Mat, b: Mat) -> Mat:
    ra, ca, cb = len(a), len(a[0]), len(b[0])
    assert ca == len(b), "inner dimensions must match"
    out = zeros(ra, cb)
    for i in range(ra):
        ai = a[i]
        oi = out[i]
        for k in range(ca):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = b[k]
            for j in range(cb):
                oi[j] += aik * bk[j]
    return out


def mat_vec(a: Mat, x: Sequence[float]) -> List[float]:
    return [sum(a[i][j] * x[j] for j in range(len(x))) for i in range(len(a))]


def transpose(a: Mat) -> Mat:
    return [list(row) for row in zip(*a)]


def mat_add(a: Mat, b: Mat) -> Mat:
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def mat_sub(a: Mat, b: Mat) -> Mat:
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def mat_scale(a: Mat, s: float) -> Mat:
    return [[v * s for v in row] for row in a]


def inverse(a: Mat) -> Mat:
    """Inverse of a square matrix via Gauss-Jordan with partial pivoting.

    Intended for the small (<= 12x12) systems the estimators use. Raises
    ``ValueError`` on a singular matrix so a broken filter fails loudly.
    """
    n = len(a)
    aug = [list(a[i]) + [1.0 if j == i else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-15:
            raise ValueError("matrix is singular to working precision")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        piv = aug[col][col]
        inv_piv = 1.0 / piv
        aug[col] = [v * inv_piv for v in aug[col]]
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            aug[r] = [aug[r][j] - factor * aug[col][j] for j in range(2 * n)]
    return [row[n:] for row in aug]


def symmetrize(a: Mat) -> Mat:
    """Average with the transpose - keeps covariance matrices symmetric under
    accumulated floating-point error."""
    n = len(a)
    return [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]
