"""Unit tests for the pose + IMU joint-angle fusion filter.

Ground truth is a known angle trajectory. Pose gives a noisy low-rate angle;
the IMU gives a smooth high-rate rate. The fused estimate should beat the raw
pose samples and stay smooth between them.
"""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from biomech_teleop.pose_imu_fusion import JointKalman, MultiJointFusion  # noqa: E402


def truth(t):
    return 0.6 * math.sin(2 * math.pi * 0.7 * t) + 0.15 * math.sin(2 * math.pi * 1.9 * t)


def truth_rate(t):
    return (0.6 * 2 * math.pi * 0.7 * math.cos(2 * math.pi * 0.7 * t)
            + 0.15 * 2 * math.pi * 1.9 * math.cos(2 * math.pi * 1.9 * t))


class TestJointFusion(unittest.TestCase):
    def test_fusion_beats_pose_only(self):
        rng = random.Random(5)
        kf = JointKalman(accel_noise=60.0)
        imu_dt = 0.005            # 200 Hz
        pose_every = 20           # -> 10 Hz pose
        pose_sigma = 0.06         # rad
        rate_sigma = 0.03         # rad/s

        n = int(30 / imu_dt)
        fused_sq = 0.0
        pose_sq = 0.0
        pose_count = 0
        for i in range(n):
            t = i * imu_dt
            kf.predict(imu_dt)
            kf.update_rate(truth_rate(t) + rng.gauss(0, rate_sigma), noise=rate_sigma)
            if i % pose_every == 0:
                zp = truth(t) + rng.gauss(0, pose_sigma)
                kf.update_angle(zp, noise=pose_sigma)
                pose_sq += (zp - truth(t)) ** 2
                pose_count += 1
            if t > 3.0:  # skip the lock-in transient in the error metric
                fused_sq += (kf.angle - truth(t)) ** 2

        fused_rmse = math.sqrt(fused_sq / (n - int(3.0 / imu_dt)))
        pose_rmse = math.sqrt(pose_sq / pose_count)
        self.assertLess(fused_rmse, pose_rmse, f"fused {fused_rmse:.4f} !< pose {pose_rmse:.4f}")
        self.assertLess(fused_rmse, 0.05)

    def test_smooth_between_pose_updates(self):
        # With only rate updates between sparse pose fixes, the estimate must not
        # jump - consecutive samples stay close.
        rng = random.Random(9)
        kf = JointKalman(accel_noise=60.0)
        dt = 0.005
        prev = kf.angle
        max_jump = 0.0
        for i in range(4000):
            t = i * dt
            kf.predict(dt)
            kf.update_rate(truth_rate(t) + rng.gauss(0, 0.03), noise=0.03)
            if i % 40 == 0:
                kf.update_angle(truth(t) + rng.gauss(0, 0.06), noise=0.06)
            if t > 3.0:
                max_jump = max(max_jump, abs(kf.angle - prev))
            prev = kf.angle
        # one 5 ms step of a ~1 rad/s signal moves << 0.05 rad
        self.assertLess(max_jump, 0.05)

    def test_multi_joint_container(self):
        fus = MultiJointFusion(["knee", "hip"], accel_noise=40.0)
        for i in range(2000):
            t = i * 0.01
            fus.predict(0.01)
            fus.update_rates({"knee": truth_rate(t)}, noise=0.02)
            if i % 10 == 0:
                fus.update_angles({"knee": truth(t)}, noise=0.05)
        self.assertLess(abs(fus.angles()["knee"] - truth(2000 * 0.01 - 0.01)), 0.1)
        self.assertIn("hip", fus.angles())


if __name__ == "__main__":
    unittest.main()
