"""Regression gate for the synthetic metrics quoted in the README.

The end-to-end demo is deterministic and ``verbose=False`` avoids writing its
CSV output.  These assertions intentionally gate the displayed precision of
the published headline rather than fragile platform-specific final bits.
"""

import os
import sys
import unittest


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEMO_DIR = os.path.join(REPO_ROOT, "demo")
sys.path.insert(0, DEMO_DIR)

from run_pipeline import run  # noqa: E402


class TestSyntheticHeadlineRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = run(verbose=False)

    def test_headline_metrics_match_readme(self):
        self.assertEqual(round(self.metrics["tilt_rmse_deg"], 2), 0.26)
        self.assertEqual(round(self.metrics["cadence_true_spm"], 1), 114.0)
        self.assertEqual(round(self.metrics["cadence_est_spm"], 1), 113.0)
        self.assertEqual(round(self.metrics["pose_only_knee_rmse_deg"], 2), 3.06)
        self.assertEqual(round(self.metrics["fused_knee_rmse_deg"], 2), 0.50)
        self.assertEqual(round(self.metrics["fusion_improvement_pct"]), 84)

    def test_bias_summary_matches_readme(self):
        self.assertEqual(self.metrics["gyro_bias_true"], (0.03, -0.02, 0.015))
        self.assertEqual(self.metrics["gyro_bias_est"], (0.0314, -0.0199, 0.0071))

    def test_repeat_is_identical(self):
        self.assertEqual(self.metrics, run(verbose=False))


if __name__ == "__main__":
    unittest.main()
