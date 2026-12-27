"""Check benchmark inputs and the comparison, without assuming a winner."""
import copy
import csv
import io
from pathlib import Path
import math
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "demo"))

import benchmark
import run_pipeline
import synthetic
from knee_replay import replay


class TestReplay(unittest.TestCase):
    def test_no_absolute_angle_until_pose_and_no_lookahead(self):
        grid = [0, 1, 2, 3]
        rows = list(replay(grid, [0] * 4, grid, [None, 0.7, None, 0.4]))
        self.assertIsNone(rows[0].fused)
        self.assertEqual(rows[1].fused, 0.7)
        self.assertEqual(rows[2].held, 0.7)
        self.assertAlmostEqual(rows[3].complementary, 0.67)
        self.assertEqual(rows[:3], list(replay(grid[:3], [0] * 3, [1], [0.7])))

    def test_invalid_grid_or_missing_samples(self):
        for args in [
            ([0, 1], [1], [1], [1]),
            ([0, 1], [0, 0], [1], []),
            ([0, 1], [0, 0], [0.5], [1]),
            ([0, 1], [0, 0], [2], [1]),
            ([0, 0], [0, 0], [0], [0]),
            ([0, 1], [0, 0], [0, 0], [1, 2]),
            ([0, 1], [0, 0], [1], [math.inf]),
            ([0, 1], [0, math.nan], [1], [1]),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                list(replay(*args))

    def test_no_false_zero_when_unobservable(self):
        with self.assertRaises(ValueError):
            run_pipeline.run(duration=4, verbose=False)
        with self.assertRaises(ValueError):
            benchmark.score(synthetic.generate(duration=6, dropout_prob=1), "nominal")
        with self.assertRaises(ValueError):
            benchmark.score(synthetic.generate(duration=6), "gap")

    def test_truth_only_affects_scoring(self):
        data = synthetic.generate(duration=6)
        original = list(benchmark.observations(data, "nominal"))
        score = benchmark.score(data, "nominal")
        data["knee_true"] = [0] * len(data["t"])
        self.assertEqual(original, list(benchmark.observations(data, "nominal")))
        self.assertNotEqual(score, benchmark.score(data, "nominal"))

    def test_original_pipeline_matches_an_independent_camera_frame_score(self):
        with patch.object(run_pipeline, "_write_csv") as output, patch("builtins.print"):
            metrics = run_pipeline.run()
        rows = output.call_args[0][0]
        camera = [r for r in rows if r[0] > 4 and r[2] is not None]
        self.assertEqual(len(camera), metrics["matched_frames"])
        self.assertEqual(len([r for r in rows if r[0] > 4]), metrics["imu_samples"])
        for column, key in [(2, "pose_only_knee_rmse_deg"), (3, "matched_fused_rmse_deg")]:
            mse = sum((r[column] - r[1]) ** 2 for r in camera) / len(camera)
            self.assertAlmostEqual(metrics[key], math.degrees(math.sqrt(mse)))
        self.assertAlmostEqual(metrics["fusion_improvement_pct"],
                               100 * (1 - metrics["matched_fused_rmse_deg"] /
                                      metrics["pose_only_knee_rmse_deg"]))

    def test_camera_loss_and_recovery_are_separate(self):
        data = synthetic.generate(duration=23, dropout_prob=0)
        original = copy.deepcopy(data)
        rows = list(benchmark.observations(data, "gap"))
        self.assertTrue(all(row.pose is None for row in rows[4000:4400]))
        self.assertEqual(data, original)
        counts = benchmark.score(data, "gap")
        self.assertEqual(counts["during_gap"]["samples"], 400)
        self.assertEqual(counts["first_second_back"]["samples"], 200)
        self.assertEqual(counts["camera"]["samples"], sum(
            4 < t < 20 or t >= 22 for t in data["pose_t"]))
        self.assertEqual(counts["all"]["samples"], sum(t > 4 for t in data["t"]))

    def test_delay_is_one_camera_interval(self):
        data = synthetic.generate(duration=1, dropout_prob=0)
        rows = list(benchmark.observations(data, "late_pose"))
        self.assertIsNone(rows[0].fused)
        self.assertEqual(rows[7].pose, data["pose_knee"][0])
        self.assertEqual(rows[14].pose, data["pose_knee"][1])

    def test_reproduce_published_scores(self):
        # Compare all 200 rows, including unfavorable scenarios. Permit
        # a few units of rounding across standard-library math platforms.
        table = Path(__file__).resolve().parents[2] / "docs" / "knee-scores.csv"
        out = io.StringIO()
        benchmark.write_csv(benchmark.benchmark(), out)
        actual = list(csv.reader(io.StringIO(out.getvalue())))
        with table.open(encoding="utf-8", newline="") as f:
            expected = list(csv.reader(f))
        self.assertEqual(len(expected), 201)
        self.assertEqual(len(actual), len(expected))
        self.assertEqual(actual[0], expected[0])
        for a, b in zip(actual[1:], expected[1:]):
            self.assertEqual(a[:6], b[:6])
            self.assertEqual(len(a), 10)
            self.assertEqual(len(b), 10)
            for x, y in zip(a[6:], b[6:]):
                self.assertAlmostEqual(float(x), float(y), delta=0.00001, msg=str(b[:4]))

    def test_seed_set_is_explicit_and_reproducible(self):
        with self.assertRaises(ValueError):
            benchmark.benchmark([1, 1])
        with self.assertRaises(ValueError):
            benchmark.benchmark([])
        self.assertEqual(benchmark.benchmark([17], [18]), benchmark.benchmark([17], [18]))


if __name__ == "__main__":
    unittest.main()
