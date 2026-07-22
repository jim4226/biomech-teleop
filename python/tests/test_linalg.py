"""Unit tests for the dependency-free linear algebra core."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from biomech_teleop import linalg as la  # noqa: E402


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol


class TestVectors(unittest.TestCase):
    def test_cross_orthogonal(self):
        a, b = (1.0, 2.0, 3.0), (-2.0, 0.5, 4.0)
        c = la.cross(a, b)
        self.assertTrue(approx(la.dot(c, a), 0.0))
        self.assertTrue(approx(la.dot(c, b), 0.0))

    def test_normalize_unit(self):
        v = la.normalize((3.0, 0.0, 4.0))
        self.assertTrue(approx(la.norm(v), 1.0))

    def test_normalize_zero_safe(self):
        self.assertEqual(la.normalize((0.0, 0.0, 0.0)), (0.0, 0.0, 0.0))


class TestQuaternion(unittest.TestCase):
    def test_identity_rotation(self):
        v = (1.0, -2.0, 0.5)
        self.assertEqual(la.q_rotate(la.QUAT_IDENTITY, v), v)

    def test_axis_angle_90_about_z(self):
        q = la.q_from_axis_angle((0, 0, 1), math.pi / 2)
        r = la.q_rotate(q, (1.0, 0.0, 0.0))
        for got, want in zip(r, (0.0, 1.0, 0.0)):
            self.assertTrue(approx(got, want, 1e-9))

    def test_exp_log_roundtrip(self):
        for rv in [(0.1, -0.2, 0.05), (1.2, 0.0, -0.3), (1e-9, 0.0, 0.0)]:
            back = la.q_to_rotvec(la.q_from_rotvec(rv))
            for got, want in zip(back, rv):
                self.assertTrue(approx(got, want, 1e-6), f"{back} vs {rv}")

    def test_small_angle_map_is_smooth(self):
        # near-zero rotation vector must not divide by zero and stays unit-norm
        q = la.q_from_rotvec((1e-10, -1e-10, 2e-10))
        self.assertTrue(approx(la.q_norm(q), 1.0, 1e-9))

    def test_mul_matches_matrix_composition(self):
        q1 = la.q_from_axis_angle((0, 1, 0), 0.7)
        q2 = la.q_from_axis_angle((1, 0, 0), -0.4)
        v = (0.3, 0.9, -0.2)
        # rotating by q1∘q2 equals rotating by q2 then q1
        direct = la.q_rotate(la.q_mul(q1, q2), v)
        staged = la.q_rotate(q1, la.q_rotate(q2, v))
        for a, b in zip(direct, staged):
            self.assertTrue(approx(a, b, 1e-9))

    def test_rotation_preserves_length(self):
        q = la.q_from_axis_angle((0.3, -0.5, 0.8), 1.1)
        v = (2.0, -1.0, 0.5)
        self.assertTrue(approx(la.norm(la.q_rotate(q, v)), la.norm(v), 1e-9))

    def test_from_two_vectors(self):
        a, b = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
        q = la.q_from_two_vectors(a, b)
        r = la.q_rotate(q, a)
        for got, want in zip(r, la.normalize(b)):
            self.assertTrue(approx(got, want, 1e-9))

    def test_from_two_vectors_antiparallel(self):
        a, b = (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)
        q = la.q_from_two_vectors(a, b)
        r = la.q_rotate(q, a)
        for got, want in zip(r, b):
            self.assertTrue(approx(got, want, 1e-6))

    def test_angle_between(self):
        q1 = la.q_from_axis_angle((0, 0, 1), 0.3)
        q2 = la.q_from_axis_angle((0, 0, 1), 0.9)
        self.assertTrue(approx(la.q_angle_between(q1, q2), 0.6, 1e-9))


class TestMatrix(unittest.TestCase):
    def test_mul_identity(self):
        a = [[1.0, 2.0], [3.0, 4.0]]
        self.assertEqual(la.mat_mul(a, la.eye(2)), a)

    def test_inverse_roundtrip(self):
        a = [[4.0, 3.0, 0.0], [3.0, 4.0, -1.0], [0.0, -1.0, 4.0]]
        inv = la.inverse(a)
        prod = la.mat_mul(a, inv)
        for i in range(3):
            for j in range(3):
                self.assertTrue(approx(prod[i][j], 1.0 if i == j else 0.0, 1e-9))

    def test_inverse_singular_raises(self):
        with self.assertRaises(ValueError):
            la.inverse([[1.0, 2.0], [2.0, 4.0]])

    def test_transpose(self):
        a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        self.assertEqual(la.transpose(a), [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])


if __name__ == "__main__":
    unittest.main()
