"""Analytical, causal and paired-score checks for the optional recovery test."""
import copy
import csv
import io
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demo"))

import benchmark
import recovery
import synthetic
from biomech_teleop.pose_imu_fusion import InnovationResetFilter, RateBiasFilter


class TestInnovationResetFilter(unittest.TestCase):
    def test_signed_pre_update_residual(self):
        f = RateBiasFilter(0, angle_noise=1, rate_noise=1, bias_std=1)
        f.predict(1, 1)  # P_angle = 3, R = 1, expected angle = 1
        self.assertEqual(f.normalized_innovation(0), -0.5)
        self.assertEqual(f.normalized_innovation(2), 0.5)
        f.update_angle(0)
        self.assertEqual((f.angle, f.bias), (0.25, 0.25))

    def test_signed_block_threshold_and_cancellation(self):
        for magnitude, alternate, expect in [(1.23, False, False), (1.24, False, True),
                                             (-1.24, False, True), (3.0, True, False)]:
            f, reference = InnovationResetFilter(0), RateBiasFilter(0)
            for i in range(8):
                f.predict(0, 0.035)
                reference.predict(0, 0.035)
                # Choose a pose giving exactly the specified pre-update z.
                inv_std = reference.normalized_innovation(reference.angle + 1)
                z = -magnitude if alternate and i % 2 else magnitude
                pose = reference.angle + z / inv_std
                reference.update_angle(pose)
                self.assertEqual(f.update_angle(pose), expect and i == 7)
                if not expect or i < 7:
                    self.assertEqual((f.angle, f.bias), (reference.angle, reference.bias))

    def test_partial_block_survives_gap_and_promotes_full_posterior(self):
        f = InnovationResetFilter(0)
        recent = RateBiasFilter(1)
        for i in range(8):
            dt = 1.75 if i == 4 else 0.035
            previous_bias = f.bias
            f.predict(0.01, dt)
            self.assertEqual(f.bias, previous_bias)
            pose = 1 + i * 0.005
            if i:
                recent.predict(0.01, dt)
                recent.update_angle(pose)
            self.assertEqual(f.update_angle(pose), i == 7)
        # Matching later updates checks covariance as well as the state.
        for i in range(4):
            for filt in (f, recent):
                filt.predict(0.2, 0.03)
                filt.update_angle(1.03 + i * 0.01)
            self.assertEqual((f.angle, f.bias), (recent.angle, recent.bias))

    def test_invalid_input_does_not_advance_block(self):
        f = InnovationResetFilter(0)
        f.update_angle(1)
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                f.update_angle(value)
            with self.assertRaises(ValueError):
                f.predict(value, 0.01)
        with self.assertRaises(ValueError):
            f.predict(0, 0)
        self.assertEqual([f.update_angle(1) for _ in range(7)], [False] * 6 + [True])


class TestRecoveryExperiment(unittest.TestCase):
    def test_reproduce_all_scores_and_reset_times(self):
        buffer = io.StringIO()
        recovery.write_csv(recovery.benchmark(), buffer)
        buffer.seek(0)
        actual = list(csv.reader(buffer))
        with (ROOT / "docs" / "recovery-scores.csv").open(encoding="utf-8", newline="") as f:
            published = list(csv.reader(f))
        self.assertEqual(len(published), 1369)  # Header + 24 * (1 + 4 * 14).
        self.assertEqual(len(actual), len(published))
        self.assertEqual(actual[0], published[0])
        counts = {"all": 8199, "gap": 400, "first_3s": 600, "late": 2600}
        for row, expected in zip(actual[1:], published[1:]):
            self.assertEqual(len(row), 12)
            self.assertEqual(row[:6], expected[:6])
            self.assertEqual(int(row[5]), counts.get(row[4], 200))
            self.assertEqual(row[-1], expected[-1])
            for got, want in zip(row[6:-1], expected[6:-1]):
                self.assertAlmostEqual(float(got), float(want), delta=1e-5, msg=str(row[:5]))

    def test_no_lookahead_and_restart_only_after_long_gap(self):
        grid = [0, 0.25, 0.5, 0.75, 1.0]
        poses = [None, 0.1, 0.4, None, 0.7]
        rows = list(recovery.estimates(grid, [0] * 5, grid, poses))
        self.assertEqual(rows[0], (None, False))
        self.assertEqual(rows[:4], list(recovery.estimates(grid[:4], [0] * 4, grid[1:3], poses[1:3])))
        self.assertEqual(rows[2][0][3], rows[2][0][2])  # exactly 250 ms
        self.assertEqual(rows[-1][0][3], 0.7)
        self.assertEqual(rows[-1][0][4], rows[-1][0][2])

    def test_injected_offsets_and_camera_error(self):
        times = [19, 20, 21, 22, 22.5, 23]
        data = {"t": times, "pose_t": times, "knee_rate_imu": [0] * 6,
                "pose_knee": [0, 0, 0, 0, None, 0]}
        original = copy.deepcopy(data)
        with patch.object(recovery, "estimates") as estimates:
            for condition, rates in [("ordinary", [0] * 6), ("steady", [1] * 6),
                                     ("onset", [1] + [-1] * 5), ("midway", [1, 1] + [-1] * 4),
                                     ("pose_error", [1] * 6)]:
                recovery.observations(data, condition, 1)
                poses = original["pose_knee"][:] if condition == "ordinary" else [0, None, None, 0, None, 0]
                if condition == "pose_error":
                    poses[3] = math.radians(6)
                estimates.assert_called_with(times, rates, times, poses)
        self.assertEqual(data, original)

    def test_same_old_estimators_and_truth_only_in_scoring(self):
        data = synthetic.generate(duration=6, seed=43)
        expected = benchmark.score(data, "nominal")["all"]
        score, resets = recovery.score(data, "ordinary", 0)
        self.assertEqual(score["all"].samples, expected["samples"])
        for new, old in zip(recovery.METHODS[:3], ["complementary", "kalman", "bias_filter"]):
            self.assertEqual(score["all"].rmse_deg[new], expected["rmse_deg"][old])
        before = list(recovery.observations(data, "ordinary", 0))
        data["knee_true"] = [0] * len(data["t"])
        self.assertEqual(before, list(recovery.observations(data, "ordinary", 0)))
        changed, new_resets = recovery.score(data, "ordinary", 0)
        self.assertNotEqual(score, changed)
        self.assertEqual(resets, new_resets)

    def test_recovery_needs_two_consecutive_strict_successes(self):
        scores = {name: recovery.Window(200, {"simple": 1.0}) for name in recovery.BINS}
        trial = recovery.Trial(1, 1, 0, scores, [])
        for i in (0, 2, 4, 6, 8):
            scores[recovery.BINS[i]].rmse_deg["simple"] = 0.99
        self.assertIsNone(recovery.recovery_time(trial, "simple"))
        scores[recovery.BINS[9]].rmse_deg["simple"] = 0.99
        self.assertEqual(recovery.recovery_time(trial, "simple"), 10)

    def test_frozen_criteria_include_exact_limits_and_reject_missing_seeds(self):
        def make_trial(i):
            # With six ties and eighteen wins the mean is exactly 75% of fixed.
            scores = {name: recovery.Window(1, {"fixed": 3, "monitor": error}) for name, error in
                      [("all", 3.05), ("gap", 3.1), ("first_3s", 2 if i < 18 else 3)]}
            return recovery.Trial(6101 + i, 1, 0, scores, [])

        runs = {c: [make_trial(i) for i in range(24)] for c in recovery.CONDITIONS}
        self.assertTrue(all(recovery.decision(runs).values()))
        runs["midway"][0].scores["first_3s"].rmse_deg["monitor"] = 2.000001
        runs["onset"][0].scores["first_3s"].rmse_deg["monitor"] = 3
        runs["onset"][1].scores["first_3s"].rmse_deg["monitor"] = 1
        runs["steady"][0].scores["gap"].rmse_deg["monitor"] = 3.100001
        checks = recovery.decision(runs)
        self.assertFalse(checks["midway", "first_3s"])
        self.assertFalse(checks["onset", "first_3s"])
        self.assertFalse(checks["steady", "gap"])
        runs["steady"].pop()
        with self.assertRaises(ValueError):
            recovery.decision(runs)


if __name__ == "__main__":
    unittest.main()
