"""Unit tests for the quaternion MEKF.

The IMU is synthetic and fully controlled, so we can assert the filter recovers
the ground-truth tilt, drives its own uncertainty down, and estimates the part
of the gyro bias that is actually observable.
"""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from biomech_teleop import linalg as la  # noqa: E402
from biomech_teleop.imu_ekf import ImuEkf  # noqa: E402

G = 9.81


def accel_at_rest(q_true, rng, sigma):
    """Specific force (+g up) rotated into the body frame, plus white noise."""
    a = la.q_rotate(la.q_conj(q_true), (0.0, 0.0, G))
    return tuple(a[i] + rng.gauss(0.0, sigma) for i in range(3))


class TestGyroPropagation(unittest.TestCase):
    def test_constant_rate_matches_analytic(self):
        ekf = ImuEkf()
        rate = (0.0, 0.0, 0.7)  # rad/s about world/body z from identity
        dt, steps = 0.001, 1000  # 1 s -> 0.7 rad
        for _ in range(steps):
            ekf.predict(rate, dt)
        expected = la.q_from_axis_angle((0, 0, 1), 0.7)
        self.assertLess(la.q_angle_between(ekf.orientation, expected), 1e-3)


class TestStaticConvergence(unittest.TestCase):
    def test_recovers_tilt_and_observable_bias(self):
        rng = random.Random(1)
        roll_t, pitch_t = 0.30, -0.20
        q_true = la.q_mul(
            la.q_from_axis_angle((0, 0, 1), 0.0),
            la.q_mul(la.q_from_axis_angle((0, 1, 0), pitch_t),
                     la.q_from_axis_angle((1, 0, 0), roll_t)),
        )
        bias_true = (0.02, -0.015, 0.01)

        ekf = ImuEkf(gyro_noise=0.005, gyro_bias_noise=1e-4, accel_noise=0.3)
        ekf.init_from_accel(accel_at_rest(q_true, random.Random(99), 0.0))

        sigma0 = ekf.attitude_sigma()
        dt = 0.01
        for _ in range(4000):  # 40 s at 100 Hz
            gyro = tuple(bias_true[i] + rng.gauss(0.0, 0.005) for i in range(3))
            ekf.predict(gyro, dt)
            ekf.update_accel(accel_at_rest(q_true, rng, 0.15))

        roll, pitch, _ = ekf.euler_rpy()
        self.assertLess(abs(roll - roll_t), 0.02, f"roll {roll} vs {roll_t}")
        self.assertLess(abs(pitch - pitch_t), 0.02, f"pitch {pitch} vs {pitch_t}")

        # The accel update's Jacobian [h]_× has null space span{h}, so the
        # attitude error about the gravity axis h (i.e. yaw) is unobservable and
        # its variance legitimately grows. The *observable* tilt uncertainty -
        # the part orthogonal to h - must shrink well below the initial value.
        h = la.normalize(la.q_rotate(la.q_conj(q_true), (0.0, 0.0, G)))
        Patt = [row[0:3] for row in ekf.P[0:3]]
        Ph = la.mat_vec(Patt, h)
        tilt_var = (Patt[0][0] + Patt[1][1] + Patt[2][2]) - la.dot(h, Ph)
        tilt_sigma = math.sqrt(max(0.0, tilt_var))
        self.assertLess(tilt_sigma, 0.5 * sigma0, f"tilt sigma {tilt_sigma} vs sigma0 {sigma0}")

        # Likewise, only the gyro-bias component orthogonal to gravity is
        # observable; project the bias error onto that plane and require it small.
        berr = la.sub(tuple(ekf.bias), bias_true)
        berr_obs = la.sub(berr, la.scale(h, la.dot(berr, h)))
        self.assertLess(la.norm(berr_obs), 0.01, f"observable bias error {la.norm(berr_obs)}")


class TestHeadingObservability(unittest.TestCase):
    def test_heading_update_fixes_yaw(self):
        rng = random.Random(7)
        yaw_t = 0.9
        q_true = la.q_from_axis_angle((0, 0, 1), yaw_t)
        m_world = (1.0, 0.0, 0.0)  # magnetic north, horizontal

        ekf = ImuEkf(accel_noise=0.2)
        dt = 0.01
        for _ in range(2000):
            ekf.predict((0.0, 0.0, 0.0), dt)
            ekf.update_accel(accel_at_rest(q_true, rng, 0.1))
            m_body = tuple(v + rng.gauss(0.0, 0.02)
                           for v in la.q_rotate(la.q_conj(q_true), m_world))
            ekf.update_heading(m_body, m_world)

        _, _, yaw = ekf.euler_rpy()
        self.assertLess(abs(math.atan2(math.sin(yaw - yaw_t), math.cos(yaw - yaw_t))), 0.05)


if __name__ == "__main__":
    unittest.main()
