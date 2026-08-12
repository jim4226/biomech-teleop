"""Contract tests for the network-free PhysioNet gait CSV adapters."""

import math
import os
import tempfile
import unittest

from fixtures import NoNetworkMixin
from fixtures.physionet_gait_factory import create_trial
from biomech_teleop.datasets.physionet_gait import (
    ForcePlateSeries,
    KinematicsSeries,
    QCFailure,
    read_force_plate_csv,
    read_joint_angles_csv,
)


class TestJointAngleLoader(NoNetworkMixin, unittest.TestCase):
    def test_reads_dataset_shaped_named_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0)
            series = read_joint_angles_csv(paths.joint_angles, side="left")

        self.assertIsInstance(series, KinematicsSeries)
        self.assertEqual(len(series.time_s), 60)
        self.assertEqual(len(series.knee_flexion_deg), 60)
        self.assertEqual(series.time_source, "frame")
        self.assertAlmostEqual(series.time_s[1], 1.0 / 60.0, places=8)
        self.assertAlmostEqual(series.knee_flexion_deg[0], 20.0, places=8)
        self.assertTrue(os.path.isabs(series.source_path))

    def test_selects_right_knee(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0)
            series = read_joint_angles_csv(paths.joint_angles, side="right")

        self.assertAlmostEqual(series.knee_flexion_deg[0], 20.0, places=8)
        self.assertLess(series.knee_flexion_deg[15], 0.0)

    def test_header_matching_is_case_insensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0, uppercase_headers=True)
            series = read_joint_angles_csv(paths.joint_angles, side="left")
        self.assertEqual(len(series.knee_flexion_deg), 60)

    def test_xsens_frame_is_used_when_timestamp_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0, joint_timestamp_mode="missing")
            series = read_joint_angles_csv(paths.joint_angles, sample_rate_hz=50.0)

        self.assertEqual(series.time_source, "frame")
        self.assertEqual(series.time_s[:3], (0.0, 0.02, 0.04))

    def test_xsens_frame_is_authoritative_over_nonmonotonic_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0, joint_timestamp_mode="nonmonotonic")
            series = read_joint_angles_csv(paths.joint_angles, sample_rate_hz=60.0)

        self.assertEqual(series.time_source, "frame")
        self.assertTrue(all(b > a for a, b in zip(series.time_s, series.time_s[1:])))
        self.assertAlmostEqual(series.time_s[-1], 59.0 / 60.0)

    def test_skipped_frame_preserves_a_detectable_time_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(
                tmp, duration_s=1.0, joint_timestamp_mode="missing",
                kinematics_gap_s=0.5,
            )
            series = read_joint_angles_csv(paths.joint_angles)

        self.assertEqual(series.time_source, "frame")
        self.assertAlmostEqual(
            max(b - a for a, b in zip(series.time_s, series.time_s[1:])),
            31.0 / 60.0,
        )

    def test_duplicate_backward_or_fractional_frame_fails_closed(self):
        for mode in ("duplicate", "backward", "fractional"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                paths = create_trial(tmp, duration_s=1.0, frame_mode=mode)
                with self.assertRaises(QCFailure) as raised:
                    read_joint_angles_csv(paths.joint_angles)
                self.assertEqual(raised.exception.code, "invalid_frame_sequence")

    def test_missing_knee_column_is_structured_qc_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0, malformed_joint=True)
            with self.assertRaises(QCFailure) as raised:
                read_joint_angles_csv(paths.joint_angles)

        payload = raised.exception.to_dict()
        self.assertEqual(payload["code"], "missing_required_header")
        self.assertIn("message", payload)
        self.assertIn("details", payload)

    def test_missing_file_is_structured_qc_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(QCFailure) as raised:
                read_joint_angles_csv(os.path.join(tmp, "absent.csv"))
        self.assertEqual(raised.exception.code, "file_not_found")

    def test_invalid_numeric_has_an_explicit_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0, invalid_joint_numeric=True)
            with self.assertRaises(QCFailure) as raised:
                read_joint_angles_csv(paths.joint_angles, side="left")
        self.assertEqual(raised.exception.code, "invalid_numeric")

    def test_ambiguous_normalized_header_is_not_guessed(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0, ambiguous_joint=True)
            with self.assertRaises(QCFailure) as raised:
                read_joint_angles_csv(paths.joint_angles)
        self.assertEqual(raised.exception.code, "ambiguous_header")

    def test_rejects_invalid_side_and_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0)
            with self.assertRaises((QCFailure, ValueError)):
                read_joint_angles_csv(paths.joint_angles, side="middle")
            with self.assertRaises((QCFailure, ValueError)):
                read_joint_angles_csv(paths.joint_angles, sample_rate_hz=0.0)


class TestForcePlateLoader(NoNetworkMixin, unittest.TestCase):
    def test_reads_bilateral_named_force_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=2.0)
            series = read_force_plate_csv(paths.force_plate)

        self.assertIsInstance(series, ForcePlateSeries)
        self.assertEqual(len(series.time_s), 2000)
        self.assertEqual(len(series.left_fz_n), 2000)
        self.assertEqual(len(series.right_fz_n), 2000)
        self.assertEqual(series.time_source, "column")
        self.assertTrue(all(math.isfinite(v) for v in series.left_fz_n))
        self.assertGreater(max(series.left_fz_n), 700.0)

    def test_force_timestamp_fallback_uses_declared_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0, force_timestamp_mode="missing")
            series = read_force_plate_csv(paths.force_plate, sample_rate_hz=500.0)

        self.assertEqual(series.time_source, "sample_rate")
        self.assertEqual(series.time_s[:3], (0.0, 0.002, 0.004))

    def test_implausible_timestamp_rate_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0, force_timestamp_mode="wrong_rate")
            series = read_force_plate_csv(paths.force_plate, sample_rate_hz=1000.0)

        self.assertEqual(series.time_source, "sample_rate")
        self.assertEqual(series.time_s[:3], (0.0, 0.001, 0.002))

    def test_force_headers_are_selected_by_name_not_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=2.0)
            series = read_force_plate_csv(paths.force_plate)
        self.assertGreater(max(series.left_fz_n), 700.0)
        self.assertGreater(max(series.right_fz_n), 700.0)

    def test_invalid_force_numeric_has_an_explicit_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0, invalid_force_numeric=True)
            with self.assertRaises(QCFailure) as raised:
                read_force_plate_csv(paths.force_plate)
        self.assertEqual(raised.exception.code, "invalid_numeric")

    def test_ambiguous_force_header_is_not_guessed(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0, ambiguous_force=True)
            with self.assertRaises(QCFailure) as raised:
                read_force_plate_csv(paths.force_plate)
        self.assertEqual(raised.exception.code, "ambiguous_header")

    def test_missing_force_file_is_structured_qc_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=1.0, missing_force=True)
            with self.assertRaises(QCFailure) as raised:
                read_force_plate_csv(paths.force_plate)
        self.assertEqual(raised.exception.code, "file_not_found")


if __name__ == "__main__":
    unittest.main()
