"""Causal, analytic and paired-data checks for the camera-return test."""
import copy
import csv
import io
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demo"))

import return_test
import synthetic
from biomech_teleop.camera_return import CameraReturnFilter, _ResidualModel
from biomech_teleop.pose_imu_fusion import RateBiasFilter


class CameraReturnTests(unittest.TestCase):
    def test_single_observation_matches_marginal_gaussian(self):
        # y = 2 * rate + 2 * shift + noise, all independent unit normals.
        # The marginal variance is 9 and E[rate | y=3] = 2/3.
        model = _ResidualModel(0.5, fraction=1, duration=3)
        score, age, rate = model.observe(0, 2, {"bias_std": 1, "angle_noise": 1}, 3)
        self.assertAlmostEqual(score, math.log(0.5) + 4 - math.log(3))
        self.assertEqual(age, 2)
        self.assertAlmostEqual(rate, 2 / 3)

    def test_no_outage_matches_fixed_filter_exactly(self):
        fixed, guard = RateBiasFilter(0), CameraReturnFilter(0)
        for i in range(20):
            for f in (fixed, guard):
                f.predict(i * 0.03, 0.25)
                f.update_angle(i * 0.002)
            self.assertFalse(guard.watching)
            self.assertEqual((fixed.angle, fixed.bias), (guard.angle, guard.bias))

    def test_rate_step_and_camera_shift_resolve_differently(self):
        for sign in (-1, 1):
            for change in (False, True):
                with self.subTest(sign=sign, change=change):
                    f = CameraReturnFilter(0)
                    rate = sign * 0.04 if change else 0
                    f.predict(rate, 2)
                    self.assertFalse(f.watching)
                    for i in range(97):
                        if i:
                            f.predict(rate, 1 / 32)
                        # Both conditions share a bad first second of camera data.
                        pose = -sign * math.radians(6) if i < 32 else 0.0
                        self.assertEqual(f.update_angle(pose), i == 96 and change)
                        self.assertEqual(f.watching, i < 96)
                        self.assertTrue(0 <= f.restart_weight <= 1)
                    self.assertAlmostEqual(f.bias, rate, delta=0.005)
                    self.assertAlmostEqual(f.angle, 0, delta=0.01)

    def test_repeat_outage_and_invalid_input(self):
        f = CameraReturnFilter(0)
        f.predict(0, 0.5)
        f.update_angle(0.01)
        clean = copy.deepcopy(f)
        for x in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                f.predict(x, 0.1)
            with self.assertRaises(ValueError):
                f.update_angle(x)
        with self.assertRaises(ValueError):
            f.predict(0, 0)
        for dt in (0.1, 0.2, 1.0, 0.05):
            for item in (clean, f):
                item.predict(0.02, dt)
                item.update_angle(-0.08)
            self.assertEqual((f.angle, f.bias, f.restart_weight),
                             (clean.angle, clean.bias, clean.restart_weight))
        self.assertTrue(f.watching)

    def test_absent_pose_and_future_independence(self):
        times = [0, 0.2, 1.2, 1.3, 1.4]
        angles = [None, 0.1, 0.4, 0.35, 0.42]
        first = list(return_test.estimates(times, [0] * 5, times, angles))
        second = list(return_test.estimates(times, [0] * 4 + [3], times, angles[:4] + [1]))
        self.assertEqual(first[0], (None, (False, False)))
        self.assertEqual(first[:4], second[:4])
        self.assertNotEqual(first[4], second[4])

    def test_published_rows_match_replay(self):
        buffer = io.StringIO()
        return_test.save_scores(buffer, return_test.trials())
        buffer.seek(0)
        actual = list(csv.reader(buffer))
        with (ROOT / "docs" / "camera-return-scores.csv").open(encoding="utf-8") as stream:
            expected = list(csv.reader(stream))
        self.assertEqual(len(expected), 1 + 24 * 2 * 8)
        self.assertEqual(len(actual), len(expected))
        self.assertEqual(actual[0], expected[0])
        for got, reference in zip(actual[1:], expected[1:]):
            self.assertEqual(len(got), 14)
            self.assertEqual(got[:4], reference[:4])
            self.assertEqual(got[-2:], reference[-2:])
            for value, target in zip(got[4:-2], reference[4:-2]):
                self.assertAlmostEqual(float(value), float(target), delta=1e-5, msg=got[:4])

    def test_pairing_and_scores_on_synthetic_walk(self):
        data = synthetic.generate(duration=30, seed=311)
        original = copy.deepcopy(data)
        a = return_test.run(data, 311, "shift", 1)
        b = return_test.run(data, 311, "at_onset", 1)
        self.assertEqual(data, original)
        self.assertEqual(a, return_test.run(data, 311, "shift", 1))
        self.assertLess(a.early[-1], a.early[2])
        self.assertLess(b.late[-1], b.late[1])
        self.assertEqual((a.guard_resets, b.guard_resets), (0, 1))
        with self.assertRaises(ValueError):
            return_test.run(synthetic.generate(duration=2), 311, "shift", 1)
        data["knee_true"].pop()
        with self.assertRaises(ValueError):
            return_test.run(data, 311, "shift", 1)


if __name__ == "__main__":
    unittest.main()
