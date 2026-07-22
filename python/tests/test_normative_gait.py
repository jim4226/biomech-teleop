"""Unit tests for the normative gait reference and H1 leg retarget."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from biomech_teleop import normative_gait as ng  # noqa: E402


class TestNormativeGait(unittest.TestCase):
    def test_curves_have_expected_length(self):
        for joint in ("hip", "knee", "ankle"):
            self.assertEqual(len(ng.NORMATIVE_GAIT[joint].mean), ng.GAIT_SAMPLES)
            self.assertEqual(len(ng.NORMATIVE_GAIT[joint].sd), ng.GAIT_SAMPLES)

    def test_sample_is_cyclic(self):
        for joint in ("hip", "knee", "ankle"):
            self.assertAlmostEqual(ng.sample(joint, 0.0), ng.sample(joint, 1.0), places=6)

    def test_knee_swing_peak_near_73pct(self):
        # normal gait: knee swing-flexion peak ~60 deg near 73% of the cycle
        peak_phase = max((p / 100.0 for p in range(50, 90)),
                         key=lambda p: ng.sample("knee", p))
        self.assertTrue(0.68 <= peak_phase <= 0.78, f"peak at {peak_phase}")
        self.assertGreater(ng.sample("knee", peak_phase), 55.0)

    def test_h1_leg_targets_within_limits(self):
        for i in range(101):
            phase = i / 100.0
            t = ng.h1_leg_targets(phase)
            self.assertGreaterEqual(t["knee"], -0.26 - 1e-9)
            self.assertLessEqual(t["knee"], 2.05 + 1e-9)
            self.assertGreaterEqual(t["hip_pitch"], -3.14 - 1e-9)
            self.assertLessEqual(t["ankle"], 0.52 + 1e-9)

    def test_band_returns_positive_sd(self):
        _, sd = ng.sample_band("knee", 0.5)
        self.assertGreater(sd, 0.0)


if __name__ == "__main__":
    unittest.main()
