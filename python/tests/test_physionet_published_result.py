"""Privacy and arithmetic contract for the published aggregate result."""

import json
import os
import re
import unittest

from fixtures import NoNetworkMixin


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULT = os.path.join(
    ROOT, "benchmarks", "physionet_gait", "results_v1.1.0.json"
)


class TestPublishedAggregateResult(NoNetworkMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(RESULT, "r", encoding="utf-8") as handle:
            cls.raw = handle.read()
        cls.payload = json.loads(cls.raw)

    def test_contains_no_participant_or_path_level_material(self):
        for forbidden in (
            '"subject_id"', '"training_subject_ids"', '"test_subject_ids"',
            '"subjects"', '"trials"', '"failures"', '.csv', '.edf', '.tar',
        ):
            self.assertNotIn(forbidden, self.raw)
        self.assertIsNone(re.search(r'"S\d+"', self.raw))
        self.assertIsNone(re.search(r"[A-Za-z]:\\\\|/home/|/Users/", self.raw))
        self.assertFalse(self.payload["privacy"]["participant_identifiers_included"])

    def test_qc_denominator_and_speed_strata_reconcile(self):
        qc = self.payload["quality_control"]
        self.assertEqual(qc["overall"]["passed"], 158)
        self.assertEqual(qc["overall"]["failed"], 4)
        self.assertEqual(qc["overall"]["denominator"], 162)
        self.assertAlmostEqual(qc["overall"]["rate"], 158.0 / 162.0)
        self.assertEqual(
            sum(item["passed"] for item in qc["by_speed"].values()), 158
        )
        self.assertEqual(
            sum(item["denominator"] for item in qc["by_speed"].values()), 162
        )
        self.assertEqual(
            sum(qc["overall"]["failure_counts"].values()), 4
        )

    def test_prespecified_point_targets_are_computed_not_asserted_blindly(self):
        for assessment in self.payload["target_assessment"]:
            if assessment["operator"] == "less_than":
                expected = assessment["point"] < assessment["threshold"]
            elif assessment["operator"] == "at_least":
                expected = assessment["point"] >= assessment["threshold"]
            else:
                self.fail("Unknown target operator")
            self.assertEqual(assessment["pass"], expected)
            self.assertEqual(assessment["decision_basis"], "point_estimate")

    def test_available_case_estimand_is_explicit(self):
        estimand = self.payload["estimand"]
        self.assertEqual(
            estimand["performance_missing_data_policy"],
            "available_case_conditional_on_trial_qc",
        )
        self.assertEqual(estimand["overall_successful_trial_count"], 158)
        self.assertIn("trial_level_95th_percentile", estimand["phase_p95_definition"])
        self.assertFalse(
            self.payload["uncertainty"]["selection_repeated_within_bootstrap"]
        )


if __name__ == "__main__":
    unittest.main()
