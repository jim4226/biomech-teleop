"""Analytical checks for the angle and constant-offset estimator."""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from biomech_teleop.pose_imu_fusion import RateBiasFilter


class TestRateBiasFilter(unittest.TestCase):
    def test_one_measurement_has_the_analytical_gain(self):
        # Unit variances and a 1 s step give P = [[3,-1],[-1,1]]
        # and K = [3/4, -1/4]. The observed pose is one radian below
        # the prediction, so the rate bias estimate should increase.
        f = RateBiasFilter(0, angle_noise=1, rate_noise=1, bias_std=1)
        f.predict(1.0, 1.0)
        self.assertAlmostEqual(f.angle, 1)
        self.assertAlmostEqual(f.bias, 0)
        f.update_angle(0)
        self.assertAlmostEqual(f.angle, 0.25)
        self.assertAlmostEqual(f.bias, 0.25)
        f.predict(1.0, 1.0)
        self.assertAlmostEqual(f.angle, 1)

    def test_constant_motion_with_a_signed_bias_then_a_camera_gap(self):
        for bias in [-0.03, 0.0, 0.03]:
            with self.subTest(bias=bias):
                f = RateBiasFilter(1)
                for i in range(1, 6001):
                    f.predict(0.2 + bias, 0.005)
                    if i % 7 == 0 and i <= 5600:
                        f.update_angle(1 + i * 0.005 * 0.2)
                self.assertAlmostEqual(f.bias, bias, delta=1e-4)
                self.assertAlmostEqual(f.angle, 7.0, delta=1e-3)

    def test_no_pose_means_no_new_bias_information(self):
        f = RateBiasFilter(0.75)
        for step in (0.001, 0.1, 2, 5):
            f.predict(0.05, step)
        self.assertAlmostEqual(f.angle, 0.75 + 7.101 * 0.05)
        self.assertEqual(f.bias, 0.0)

    def test_invalid_updates_leave_state_unchanged(self):
        f = RateBiasFilter(0.5)
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                RateBiasFilter(value)
            with self.assertRaises(ValueError):
                f.update_angle(value)
            with self.assertRaises(ValueError):
                f.predict(value, 0.05)
        for value in (-1, 0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                f.predict(0.1, value)
            for name in ("angle_noise", "rate_noise", "bias_std"):
                with self.assertRaises(ValueError):
                    RateBiasFilter(0, **{name: value})
        self.assertEqual((f.angle, f.bias), (0.5, 0.0))


if __name__ == "__main__":
    unittest.main()
