"""Unit tests for markerless clinical goniometry."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from biomech_teleop import pose_landmarks as pl  # noqa: E402
from biomech_teleop.pose_landmarks import Landmark  # noqa: E402
from biomech_teleop.goniometry import (  # noqa: E402
    flexion_deg, clinical_angles, GoniometryTracker,
)


def blank():
    return [Landmark(0.0, 0.0, 0.0, 1.0) for _ in range(33)]


class TestFlexionAngle(unittest.TestCase):
    def test_straight_is_zero(self):
        a, b, c = Landmark(0, 1, 0), Landmark(0, 0, 0), Landmark(0, -1, 0)
        self.assertAlmostEqual(flexion_deg(a, b, c), 0.0, places=6)

    def test_right_angle_is_ninety(self):
        a, b, c = Landmark(0, 1, 0), Landmark(0, 0, 0), Landmark(1, 0, 0)
        self.assertAlmostEqual(flexion_deg(a, b, c), 90.0, places=6)

    def test_full_bend(self):
        a, b, c = Landmark(0, 1, 0), Landmark(0, 0, 0), Landmark(0.05, 0.98, 0)
        self.assertGreater(flexion_deg(a, b, c), 160.0)


class TestClinicalAngles(unittest.TestCase):
    def test_knee_flexion_and_visibility_gate(self):
        lm = blank()
        # right knee bent 90 deg: hip above knee, ankle in front of knee
        lm[pl.R_HIP] = Landmark(0.0, 1.0, 0.0, 1.0)
        lm[pl.R_KNEE] = Landmark(0.0, 0.5, 0.0, 1.0)
        lm[pl.R_ANKLE] = Landmark(0.5, 0.5, 0.0, 1.0)
        ca = clinical_angles(lm)
        self.assertAlmostEqual(ca.knee_r, 90.0, places=5)

        # drop ankle visibility -> gated to None
        lm[pl.R_ANKLE] = Landmark(0.5, 0.5, 0.0, 0.1)
        self.assertIsNone(clinical_angles(lm).knee_r)


class TestGoniometryTracker(unittest.TestCase):
    def _knee(self, ankle):
        # flexion depends on the shank *direction*, not the ankle distance:
        # ankle straight below the knee -> 0 deg; folded back up -> large.
        lm = blank()
        lm[pl.R_HIP] = Landmark(0.0, 1.0, 0.0, 1.0)
        lm[pl.R_KNEE] = Landmark(0.0, 0.5, 0.0, 1.0)
        lm[pl.R_ANKLE] = Landmark(ankle[0], ankle[1], 0.0, 1.0)
        return lm

    def test_noise_floor_and_peak(self):
        tr = GoniometryTracker(window=30)
        reading = None
        for _ in range(40):
            reading = tr.update(self._knee((0.5, 0.5)))  # constant 90 deg
        self.assertAlmostEqual(reading.knee, 90.0, places=4)
        self.assertLess(reading.knee_noise, 1e-6)    # dead-steady input -> ~0 noise
        self.assertGreaterEqual(reading.knee_peak, 90.0)

    def test_peak_tracks_max(self):
        tr = GoniometryTracker()
        tr.update(self._knee((0.1, 0.02)))     # near-straight -> small flexion
        r = tr.update(self._knee((0.6, 0.9)))  # shank folded back up -> >100 deg
        self.assertGreater(r.knee_peak, 100.0)


if __name__ == "__main__":
    unittest.main()
