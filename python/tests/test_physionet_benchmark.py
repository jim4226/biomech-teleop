"""End-to-end benchmark contract over generated, non-human gait signals."""

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

from fixtures import NoNetworkMixin
from fixtures.physionet_gait_factory import create_trial
from biomech_teleop.datasets.physionet_gait import QCFailure, read_force_plate_csv, read_joint_angles_csv
from biomech_teleop.evaluation.physionet_gait import evaluate_paths, evaluate_trial


def _all_finite_numbers(value):
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_all_finite_numbers(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_finite_numbers(item) for item in value)
    return True


class TestFixtureBenchmark(NoNetworkMixin, unittest.TestCase):
    def _evaluate(self, paths):
        return evaluate_paths(
            paths.joint_angles,
            paths.force_plate,
            side="left",
            calibration_s=5.0,
            score_start_s=5.0,
            score_end_s=18.0,
            threshold_n=50.0,
            hysteresis_n=20.0,
            freq_hz0=0.9,
        )

    def test_evaluate_trial_and_paths_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=20.0, stride_hz=1.0)
            direct = evaluate_trial(
                read_joint_angles_csv(paths.joint_angles, side="left"),
                read_force_plate_csv(paths.force_plate),
                side="left",
                calibration_s=5.0,
                score_start_s=5.0,
                score_end_s=18.0,
                threshold_n=50.0,
                hysteresis_n=20.0,
                freq_hz0=0.9,
            )
            from_paths = self._evaluate(paths)

        self.assertEqual(direct.to_dict(), from_paths.to_dict())
        self.assertTrue(_all_finite_numbers(from_paths.to_dict()))

    def test_evaluator_converts_degrees_to_radians_before_estimation(self):
        from biomech_teleop.evaluation import physionet_gait as module

        seen = []

        class RecordingEstimator:
            def __init__(self, **_kwargs):
                self.phase = 0.0
                self.cadence_spm = 120.0

            def update(self, signal, _dt):
                seen.append(signal)
                self.phase = (self.phase + 0.01) % 1.0
                return self.phase

        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=20.0, stride_hz=1.0)
            kinematics = read_joint_angles_csv(paths.joint_angles, side="left")
            force = read_force_plate_csv(paths.force_plate)
            with mock.patch.object(module, "GaitPhaseEstimator", RecordingEstimator):
                try:
                    evaluate_trial(
                        kinematics, force, side="left", calibration_s=5.0,
                        score_start_s=5.0, score_end_s=18.0,
                        threshold_n=50.0, hysteresis_n=20.0,
                    )
                except QCFailure as failure:
                    # The recording stub need not produce scientifically useful
                    # wraps; this test targets only the estimator input unit.
                    self.assertIn(
                        failure.code,
                        {"no_predicted_events", "unstable_phase_calibration"},
                    )

        self.assertTrue(seen)
        self.assertLessEqual(max(abs(value) for value in seen), math.pi)
        self.assertAlmostEqual(seen[0], math.radians(20.0), places=10)

    def test_frozen_default_protocol_uses_right_side_and_full_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=60.0, stride_hz=1.0)
            payload = evaluate_paths(paths.joint_angles, paths.force_plate).to_dict()

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["side"], "right")
        self.assertEqual(
            payload["windows_s"],
            {
                "calibration_start": 0.0,
                "calibration_end": 10.0,
                "score_start": 10.0,
                "score_end": 50.0,
            },
        )
        self.assertGreaterEqual(payload["event_counts"]["score_reference"], 40)
        self.assertGreaterEqual(payload["metrics"]["score_duration_s"], 39.9)

    def test_metrics_are_physiologically_and_numerically_plausible(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=20.0, stride_hz=1.0)
            payload = self._evaluate(paths).to_dict()

        json.dumps(payload, sort_keys=True, allow_nan=False)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["protocol_version"], "custom")
        self.assertEqual(payload["analysis_plan_version"], "1.1.0")
        self.assertEqual(payload["execution_scope"], "single_trial_diagnostic")
        self.assertFalse(payload["protocol_compliant"])
        self.assertEqual(payload["side"], "left")
        self.assertGreaterEqual(payload["event_counts"]["score_reference"], 5)
        metrics = payload["metrics"]
        self.assertAlmostEqual(metrics["reference_cadence_spm"], 120.0, delta=1.0)
        self.assertGreater(metrics["estimated_cadence_spm"], 0.0)
        self.assertLess(metrics["estimated_cadence_spm"], 300.0)
        self.assertGreaterEqual(metrics["cadence_mae_spm"], 0.0)
        self.assertGreaterEqual(metrics["circular_phase_mae_cycles"], 0.0)
        self.assertLessEqual(metrics["circular_phase_mae_cycles"], 0.5)
        self.assertGreaterEqual(metrics["circular_phase_p95_cycles"], 0.0)
        self.assertLessEqual(metrics["circular_phase_p95_cycles"], 0.5)
        self.assertGreaterEqual(metrics["force_calibrated_foot_contact_timing_mae_s"], 0.0)
        self.assertGreaterEqual(metrics["force_calibrated_foot_contact_event_f1_at_100ms"], 0.0)
        self.assertLessEqual(metrics["force_calibrated_foot_contact_event_f1_at_100ms"], 1.0)
        self.assertIn("parameters", payload)
        self.assertIn("lowpass_hz", payload["parameters"])
        self.assertIn("min_contact_s", payload["parameters"])
        self.assertIn("freq_hz0", payload["parameters"])

    def test_result_json_is_byte_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp_one, tempfile.TemporaryDirectory() as tmp_two:
            paths_one = create_trial(tmp_one, duration_s=20.0, stride_hz=1.0)
            paths_two = create_trial(tmp_two, duration_s=20.0, stride_hz=1.0)
            first = json.dumps(
                self._evaluate(paths_one).to_dict(), sort_keys=True, indent=2,
                allow_nan=False,
            )
            second = json.dumps(
                self._evaluate(paths_two).to_dict(), sort_keys=True, indent=2,
                allow_nan=False,
            )
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertFalse(os.path.isabs(payload["sources"]["joint_angles_csv"]))
        self.assertFalse(os.path.isabs(payload["sources"]["force_plate_csv"]))

    def test_constant_force_plate_start_offset_is_calibratable(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=20.0, stride_hz=1.0, fp_offset_s=0.2)
            payload = self._evaluate(paths).to_dict()
        self.assertTrue(_all_finite_numbers(payload))
        self.assertLess(payload["metrics"]["circular_phase_mae_cycles"], 0.05)

    def test_short_trial_is_an_explicit_qc_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=4.0, stride_hz=1.0)
            with self.assertRaises(QCFailure) as raised:
                evaluate_paths(
                    paths.joint_angles,
                    paths.force_plate,
                    side="left",
                    calibration_s=2.0,
                    score_start_s=2.0,
                    score_end_s=10.0,
                )
        payload = raised.exception.to_dict()
        self.assertEqual(payload["code"], "insufficient_duration")
        self.assertIn("message", payload)

    def test_missing_modality_reason_is_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=20.0, missing_force=True)
            with self.assertRaises(QCFailure) as raised:
                self._evaluate(paths)
        self.assertEqual(raised.exception.code, "file_not_found")

    def test_large_kinematics_gap_is_explicitly_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(
                tmp, duration_s=20.0, stride_hz=1.0, kinematics_gap_s=1.0,
            )
            with self.assertRaises(QCFailure) as raised:
                self._evaluate(paths)
        self.assertEqual(raised.exception.code, "kinematics_gap")


class TestBenchmarkCli(NoNetworkMixin, unittest.TestCase):
    def test_cli_sanitizer_drops_embedded_posix_error_path(self):
        from biomech_teleop.cli.physionet_benchmark import _safe_details

        private = "/home/alice/private/FP_S1_0.5.csv"
        payload = _safe_details(
            {"error": "[Errno 13] Permission denied: '{}'".format(private)}
        )
        self.assertEqual(payload, {})
        self.assertNotIn(private, json.dumps(payload))

    def test_cli_refuses_to_replace_an_input_recording(self):
        from biomech_teleop.cli.physionet_benchmark import main

        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=20.0)
            with open(paths.joint_angles, "rb") as handle:
                before = handle.read()
            with contextlib.redirect_stdout(io.StringIO()):
                status = main(
                    [
                        paths.joint_angles,
                        paths.force_plate,
                        "--output",
                        paths.joint_angles,
                    ]
                )
            with open(paths.joint_angles, "rb") as handle:
                after = handle.read()
        self.assertEqual(status, 2)
        self.assertEqual(before, after)

    @unittest.skipUnless(os.name == "nt", "Windows path identity regression")
    def test_cli_refuses_mixed_case_alias_of_input(self):
        from biomech_teleop.cli.physionet_benchmark import main

        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=20.0)
            alias = paths.joint_angles.swapcase()
            with open(paths.joint_angles, "rb") as handle:
                before = handle.read()
            with contextlib.redirect_stdout(io.StringIO()):
                status = main(
                    [paths.joint_angles, paths.force_plate, "--output", alias]
                )
            with open(paths.joint_angles, "rb") as handle:
                after = handle.read()
        self.assertEqual(status, 2)
        self.assertEqual(before, after)

    def test_cli_writes_stable_json_without_downloading(self):
        from biomech_teleop.cli.physionet_benchmark import main

        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=20.0, stride_hz=1.0)
            output = os.path.join(tmp, "metrics.json")
            argv = [
                "biomech-physionet-gait",
                paths.joint_angles,
                paths.force_plate,
                "--side", "left",
                "--calibration-s", "5",
                "--score-start-s", "5",
                "--score-end-s", "18",
                "--threshold-n", "50",
                "--hysteresis-n", "20",
                "--output", output,
            ]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                status = main()
            with open(output, encoding="utf-8") as handle:
                first = handle.read()
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                status_again = main()
            with open(output, encoding="utf-8") as handle:
                second = handle.read()

        self.assertIn(status, (None, 0))
        self.assertIn(status_again, (None, 0))
        self.assertEqual(first, second)
        json.loads(first)


if __name__ == "__main__":
    unittest.main()
