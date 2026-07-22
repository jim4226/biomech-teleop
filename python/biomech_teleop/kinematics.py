"""Serial-chain forward kinematics, geometric Jacobian, and damped-least-squares IK.

This is the clean-room, hardware-agnostic version of the arm solver that drives
the Unitree H1 demo in the companion web portfolio - lifted out of the browser
and into a library you can point at any revolute chain (a robot arm, or a human
limb model built from motion-capture segment lengths).

The IK is damped least squares (Levenberg-Marquardt on the kinematics):

    dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e

``J`` is the geometric position Jacobian (column ``i`` = ``axis_i × (p_ee - p_i)``),
``λ`` damps the solution through singularities, each step is clamped, and every
joint is projected back onto its limits. The Yoshikawa manipulability
``√det(J Jᵀ)`` is reported so callers can see the chain approach a singularity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from . import linalg as la


@dataclass
class RevoluteJoint:
    name: str
    origin: la.Vec3          # translation from the previous frame (that frame's coords)
    axis: la.Vec3            # rotation axis (unit), fixed in the previous frame
    lower: float = -math.pi  # joint limit, rad
    upper: float = math.pi


@dataclass
class IKStats:
    err: float               # residual end-effector position error, meters
    iters: int
    manip: float             # Yoshikawa manipulability √det(JJᵀ); ->0 at singularity
    reachable: bool          # False when the target is outside the workspace


class SerialChain:
    """A chain of revolute joints ending in a fixed end-effector offset."""

    def __init__(self, joints: Sequence[RevoluteJoint], ee_offset: la.Vec3 = (0.0, 0.0, 0.0)):
        self.joints = list(joints)
        self.ee_offset = tuple(ee_offset)

    @property
    def n(self) -> int:
        return len(self.joints)

    def clamp_to_limits(self, q: Sequence[float]) -> List[float]:
        return [la.clamp(q[i], self.joints[i].lower, self.joints[i].upper) for i in range(self.n)]

    # -- forward kinematics -------------------------------------------------

    def fk_frames(self, q: Sequence[float]) -> Tuple[List[la.Vec3], List[la.Vec3], la.Vec3]:
        """Return (joint world positions, joint world axes, end-effector position)."""
        cur_pos: la.Vec3 = (0.0, 0.0, 0.0)
        cur_rot: la.Quat = la.QUAT_IDENTITY
        joint_pos: List[la.Vec3] = []
        joint_axis: List[la.Vec3] = []
        for i, j in enumerate(self.joints):
            p_i = la.add(cur_pos, la.q_rotate(cur_rot, j.origin))
            axis_w = la.q_rotate(cur_rot, j.axis)
            joint_pos.append(p_i)
            joint_axis.append(axis_w)
            cur_rot = la.q_normalize(la.q_mul(cur_rot, la.q_from_axis_angle(j.axis, q[i])))
            cur_pos = p_i
        ee = la.add(cur_pos, la.q_rotate(cur_rot, self.ee_offset))
        return joint_pos, joint_axis, ee

    def fk(self, q: Sequence[float]) -> la.Vec3:
        return self.fk_frames(q)[2]

    # -- Jacobian -----------------------------------------------------------

    def jacobian(self, q: Sequence[float]) -> la.Mat:
        """3xN geometric position Jacobian: column i = axis_i × (p_ee - p_i)."""
        joint_pos, joint_axis, ee = self.fk_frames(q)
        cols = []
        for i in range(self.n):
            cols.append(la.cross(joint_axis[i], la.sub(ee, joint_pos[i])))
        # assemble 3xN (rows = xyz, cols = joints)
        return [[cols[j][r] for j in range(self.n)] for r in range(3)]

    def manipulability(self, q: Sequence[float]) -> float:
        J = self.jacobian(q)
        JJt = la.mat_mul(J, la.transpose(J))  # 3x3
        det = (
            JJt[0][0] * (JJt[1][1] * JJt[2][2] - JJt[1][2] * JJt[2][1])
            - JJt[0][1] * (JJt[1][0] * JJt[2][2] - JJt[1][2] * JJt[2][0])
            + JJt[0][2] * (JJt[1][0] * JJt[2][1] - JJt[1][1] * JJt[2][0])
        )
        return math.sqrt(max(0.0, det))

    # -- inverse kinematics -------------------------------------------------

    def solve_ik(
        self,
        target: la.Vec3,
        q0: Optional[Sequence[float]] = None,
        damping: float = 0.06,
        max_iters: int = 60,
        tol: float = 1e-4,
        step_clamp: float = 0.20,
        reach_tol: float = 0.02,
    ) -> Tuple[List[float], IKStats]:
        """Solve for joint angles putting the end-effector at ``target``.

        Returns ``(q, stats)``. ``q`` is always joint-limit feasible.
        """
        q = self.clamp_to_limits(list(q0) if q0 is not None else [0.0] * self.n)
        lam2 = damping * damping
        err = float("inf")
        manip = 0.0
        it = 0
        for it in range(1, max_iters + 1):
            joint_pos, joint_axis, ee = self.fk_frames(q)
            e = la.sub(target, ee)
            err = la.norm(e)
            if err < tol:
                break

            # geometric Jacobian columns
            cols = [la.cross(joint_axis[i], la.sub(ee, joint_pos[i])) for i in range(self.n)]
            J = [[cols[j][r] for j in range(self.n)] for r in range(3)]

            JJt = la.mat_mul(J, la.transpose(J))
            manip = math.sqrt(max(0.0, _det3(JJt)))
            for d in range(3):
                JJt[d][d] += lam2
            y = la.mat_vec(la.inverse(JJt), e)          # (JJᵀ + λ²I)⁻¹ e

            dq = [la.dot(cols[i], y) for i in range(self.n)]  # Jᵀ y
            biggest = max((abs(v) for v in dq), default=0.0)
            sc = step_clamp / biggest if biggest > step_clamp else 1.0
            q = self.clamp_to_limits([q[i] + dq[i] * sc for i in range(self.n)])

        return q, IKStats(err=err, iters=it, manip=manip, reachable=err < reach_tol)


def _det3(m: la.Mat) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def planar_arm(link_lengths: Sequence[float]) -> SerialChain:
    """Convenience builder: an N-link planar arm rotating about z in the xy-plane."""
    joints = []
    for i, _ in enumerate(link_lengths):
        origin = (0.0, 0.0, 0.0) if i == 0 else (link_lengths[i - 1], 0.0, 0.0)
        joints.append(RevoluteJoint(f"j{i}", origin, (0.0, 0.0, 1.0), -math.pi, math.pi))
    return SerialChain(joints, ee_offset=(link_lengths[-1], 0.0, 0.0))
