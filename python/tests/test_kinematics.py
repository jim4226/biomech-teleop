"""Unit tests for serial-chain FK, Jacobian, and DLS inverse kinematics."""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from biomech_teleop import linalg as la  # noqa: E402
from biomech_teleop.kinematics import RevoluteJoint, SerialChain, planar_arm  # noqa: E402


class TestForwardKinematics(unittest.TestCase):
    def test_planar_2r_closed_form(self):
        L1, L2 = 0.5, 0.4
        chain = planar_arm([L1, L2])
        for q0, q1 in [(0.0, 0.0), (0.3, -0.7), (1.2, 0.9)]:
            ee = chain.fk([q0, q1])
            want = (
                L1 * math.cos(q0) + L2 * math.cos(q0 + q1),
                L1 * math.sin(q0) + L2 * math.sin(q0 + q1),
                0.0,
            )
            for got, exp in zip(ee, want):
                self.assertAlmostEqual(got, exp, places=9)


class TestJacobian(unittest.TestCase):
    def test_matches_finite_difference(self):
        rng = random.Random(3)
        chain = planar_arm([0.4, 0.3, 0.25])
        for _ in range(20):
            q = [rng.uniform(-1.0, 1.0) for _ in range(chain.n)]
            J = chain.jacobian(q)
            eps = 1e-6
            for j in range(chain.n):
                qp = list(q); qp[j] += eps
                qm = list(q); qm[j] -= eps
                fd = la.scale(la.sub(chain.fk(qp), chain.fk(qm)), 1.0 / (2 * eps))
                for r in range(3):
                    self.assertAlmostEqual(J[r][j], fd[r], places=5)


class TestInverseKinematics(unittest.TestCase):
    def test_reaches_random_targets(self):
        rng = random.Random(11)
        chain = planar_arm([0.5, 0.4, 0.3])
        misses = 0
        for _ in range(50):
            q_true = [rng.uniform(-1.2, 1.2) for _ in range(chain.n)]
            target = chain.fk(q_true)
            q0 = [rng.uniform(-0.2, 0.2) for _ in range(chain.n)]
            q, stats = chain.solve_ik(target, q0)
            if stats.err > 1e-3:
                misses += 1
            # regardless of convergence, joint limits must hold
            for i in range(chain.n):
                self.assertLessEqual(q[i], chain.joints[i].upper + 1e-9)
                self.assertGreaterEqual(q[i], chain.joints[i].lower - 1e-9)
        self.assertLessEqual(misses, 2, f"too many IK misses: {misses}/50")

    def test_unreachable_target_flagged(self):
        chain = planar_arm([0.4, 0.3])          # max reach 0.7
        q, stats = chain.solve_ik((2.0, 0.0, 0.0))
        self.assertFalse(stats.reachable)
        self.assertGreater(stats.err, 0.1)

    def test_out_of_plane_target_unreachable(self):
        chain = planar_arm([0.5, 0.4])          # confined to z=0
        _, stats = chain.solve_ik((0.4, 0.2, 0.5))
        self.assertFalse(stats.reachable)

    def test_manipulability_drops_at_singularity(self):
        # A planar arm confined to z=0 has zero 3D manipulability everywhere
        # (it cannot move in z) - that degeneracy is real, so we test the metric
        # on a genuinely spatial 3-DOF arm instead.
        chain = SerialChain(
            [
                RevoluteJoint("yaw", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -2.0, 2.0),
                RevoluteJoint("pitch1", (0.0, 0.0, 0.1), (0.0, 1.0, 0.0), -2.0, 2.0),
                RevoluteJoint("pitch2", (0.3, 0.0, 0.0), (0.0, 1.0, 0.0), -2.0, 2.0),
            ],
            ee_offset=(0.3, 0.0, 0.0),
        )
        bent = chain.manipulability([0.3, 0.5, -0.9])   # well-conditioned
        straight = chain.manipulability([0.0, 0.0, 0.0])  # parallel pitch axes -> singular
        on_axis = chain.manipulability([0.0, -math.pi / 2, 0.0])  # EE on yaw axis -> singular
        self.assertGreater(bent, 1e-3)
        self.assertLess(straight, 1e-9)
        self.assertLess(on_axis, 1e-9)


class TestSpatialChain(unittest.TestCase):
    def test_3d_chain_reaches(self):
        # a small 3-DOF spatial arm: yaw, pitch, pitch
        chain = SerialChain(
            [
                RevoluteJoint("yaw", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -2.0, 2.0),
                RevoluteJoint("pitch1", (0.0, 0.0, 0.1), (0.0, 1.0, 0.0), -2.0, 2.0),
                RevoluteJoint("pitch2", (0.3, 0.0, 0.0), (0.0, 1.0, 0.0), -2.0, 2.0),
            ],
            ee_offset=(0.3, 0.0, 0.0),
        )
        target = chain.fk([0.5, -0.4, 0.6])
        _, stats = chain.solve_ik(target, [0.0, 0.0, 0.0])
        self.assertTrue(stats.reachable)
        self.assertLess(stats.err, 1e-3)


if __name__ == "__main__":
    unittest.main()
