"""Network-free invariants for the frozen measured-data protocol artifacts."""

import json
import os
import unittest

from fixtures import NoNetworkMixin


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROTOCOL = os.path.join(ROOT, "benchmarks", "physionet_gait")


def _load(name):
    with open(os.path.join(PROTOCOL, name), encoding="utf-8") as handle:
        return json.load(handle)


class TestFrozenProtocolArtifacts(NoNetworkMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = _load("config.json")
        cls.manifest = _load("manifest_v1.json")
        cls.splits = _load("splits_v1.json")

    def test_versions_and_counts_agree(self):
        self.assertEqual(self.config["analysis_plan_version"], "1.1.0")
        self.assertEqual(self.config["dataset"]["version"], self.manifest["dataset"]["version"])
        self.assertEqual(self.config["cohort"]["subject_count"], self.splits["subject_count"])
        self.assertEqual(self.config["cohort"]["trial_count"], self.splits["trial_count"])
        self.assertEqual(self.splits["subject_count"], 54)
        self.assertEqual(self.splits["trial_count"], 162)
        self.assertEqual(54 * 3, 162)
        self.assertEqual(self.splits["speeds_m_s_per_subject"], [0.5, 0.75, 1.0])

    def test_folds_are_disjoint_and_cover_exactly_54_subjects(self):
        folds = [set(subjects) for subjects in self.splits["folds"].values()]
        for index, fold in enumerate(folds):
            for other in folds[index + 1:]:
                self.assertTrue(fold.isdisjoint(other))
        union = set().union(*folds)
        self.assertEqual(len(union), 54)
        expected = {f"S{index}" for index in range(1, 60)} - {
            "S2", "S3", "S8", "S24", "S45",
        }
        self.assertEqual(union, expected)
        self.assertEqual(len(folds), 5)
        self.assertEqual(sorted(len(fold) for fold in folds), [10, 11, 11, 11, 11])
        self.assertTrue(union.isdisjoint(self.splits["excluded_subject_ids"]))
        self.assertEqual(set(self.splits["excluded_subject_ids"]), {"S2", "S3", "S8", "S24", "S45"})

    def test_plan_is_prespecified_without_a_full_cohort_result(self):
        self.assertEqual(
            self.config["status"], "prespecified_before_full_cohort_run"
        )
        self.assertEqual(
            self.manifest["results_status"],
            "development_trial_inspected_full_cohort_not_run",
        )
        self.assertIn("S1_0.5", self.config["development_trials_inspected"])
        self.assertIn(
            "not externally preregistered",
            " ".join(self.config["claims_boundary"]),
        )

    def test_integrity_manifest_contains_sha256(self):
        self.assertEqual(
            self.manifest["integrity"]["imu_tar_gz_sha256"],
            "70ebdfee244c78c5726ec99be7864b99629c0b1eb02a66a558a625fd095b06b2",
        )
        self.assertTrue(
            self.manifest["integrity"]["verification_required_before_extraction_or_analysis"]
        )
        self.assertEqual(
            self.manifest["integrity"]["official_sha256_manifest_sha256"],
            "d2e302605b86e264bb7b0d710c7e19214cd5bf487d2f1c70170f9fae4961c147",
        )


if __name__ == "__main__":
    unittest.main()
