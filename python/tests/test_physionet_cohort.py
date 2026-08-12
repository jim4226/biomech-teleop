"""Fast contract tests for the frozen cohort orchestrator."""

from __future__ import annotations

import json
import hashlib
import math
import os
import re
import tempfile
import tarfile
import unittest
from pathlib import Path, PurePosixPath, PureWindowsPath
from unittest import mock

from fixtures import NoNetworkMixin
from biomech_teleop.evaluation.physionet_cohort import (
    CohortTrial,
    _precompute_canonical_records,
    _protocol,
    _verify_inputs,
    discover_cohort,
    render_cohort_json,
    run_cohort,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPOSITORY_ROOT / "benchmarks" / "physionet_gait" / "config.json"
SPLITS = REPOSITORY_ROOT / "benchmarks" / "physionet_gait" / "splits_v1.json"


def _reported_metrics(cadence, phase, speed):
    with open(CONFIG, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    names = [config["evaluation"]["primary_metric"]] + config["evaluation"]["secondary_metrics"]
    metrics = {}
    for name in names:
        if name == "trial_qc_pass_rate":
            continue
        if name == "cadence_mae_spm":
            metrics[name] = cadence
        elif name == "calibrated_circular_phase_mae_percent_cycle":
            metrics[name] = phase
        elif "phase_p95" in name:
            metrics[name] = phase + 1.0
        elif name.endswith("_f1_at_100ms"):
            metrics[name] = 0.9
        elif name.endswith("_timing_mae_ms"):
            metrics[name] = 20.0 + speed
        else:
            raise AssertionError("unrecognized configured test metric: {}".format(name))
    return metrics


class _Result:
    def __init__(self, metrics):
        self._metrics = metrics

    def to_dict(self):
        return {"status": "ok", "metrics": dict(self._metrics)}


def _make_tree(root: Path, missing=None):
    with open(SPLITS, "r", encoding="utf-8") as handle:
        splits = json.load(handle)
    subjects = [subject for members in splits["folds"].values() for subject in members]
    for subject in subjects:
        for speed in ("0.5", "0.75", "1"):
            imu = root / "Dataset" / "IMU_Data" / "IMU_{}_{}".format(subject, speed)
            force = root / "Dataset" / "FP_Data"
            imu.mkdir(parents=True, exist_ok=True)
            force.mkdir(parents=True, exist_ok=True)
            (imu / "Joint_Angles_ZXY.csv").touch()
            if missing != (subject, float(speed)):
                (force / "FP_{}_{}.csv".format(subject, speed)).touch()
    return splits


def _ids_from_paths(force_path):
    match = re.fullmatch(r"FP_(S\d+)_(\d+(?:\.\d+)?)", Path(force_path).stem)
    if not match:
        raise AssertionError("unexpected fixture path")
    return match.group(1), float(match.group(2))


def _is_absolute_string(value):
    return isinstance(value, str) and (
        os.path.isabs(value)
        or PureWindowsPath(value).is_absolute()
        or PurePosixPath(value).is_absolute()
    )


def _walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item)
    else:
        yield value


class TestFrozenCohort(NoNetworkMixin, unittest.TestCase):
    def test_canonical_grid_parses_each_trial_only_once(self):
        trial = CohortTrial(
            "S1", 0.5, Path("Joint_Angles_ZXY.csv"), Path("FP_S1_0.5.csv")
        )
        grid = [
            {"freq_hz0": frequency, "dc_tau": tau}
            for frequency in (0.7, 0.9, 1.1)
            for tau in (0.5, 1.0, 2.0)
        ]
        options = {
            "side": "right",
            "calibration_start_s": 5.0,
            "calibration_s": 10.0,
            "score_start_s": 10.0,
            "score_end_s": 50.0,
        }
        metric_names = list(_reported_metrics(1.0, 2.0, 0.5)) + [
            "trial_qc_pass_rate"
        ]
        with mock.patch(
            "biomech_teleop.evaluation.physionet_cohort.read_joint_angles_csv",
            return_value=object(),
        ) as read_joint, mock.patch(
            "biomech_teleop.evaluation.physionet_cohort.read_force_plate_csv",
            return_value=object(),
        ) as read_force, mock.patch(
            "biomech_teleop.evaluation.physionet_cohort.evaluate_trial",
            return_value=_Result(_reported_metrics(1.0, 2.0, 0.5)),
        ) as evaluate:
            cache = _precompute_canonical_records(
                {("S1", 0.5): trial},
                grid,
                options,
                metric_names,
                sample_rate_kinematics=60.0,
                sample_rate_force=1000.0,
            )

        self.assertEqual(read_joint.call_count, 1)
        self.assertEqual(read_force.call_count, 1)
        self.assertEqual(evaluate.call_count, 9)
        self.assertEqual(len(cache), 9)

    def test_canonical_protocol_hash_is_newline_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            splits = root / "splits_v1.json"
            for source, target in ((CONFIG, config), (SPLITS, splits)):
                with open(source, "r", encoding="utf-8") as handle:
                    content = handle.read()
                with open(target, "w", encoding="utf-8", newline="") as handle:
                    handle.write(content.replace("\n", "\r\n"))
            loaded_config, loaded_splits, _ = _protocol(config, splits)
        self.assertEqual(loaded_config["analysis_plan_version"], "1.1.0")
        self.assertEqual(loaded_splits["subject_count"], 54)

    def test_reordered_fold_object_is_byte_deterministic(self):
        def evaluator(_joint, force, **_kwargs):
            _subject, speed = _ids_from_paths(force)
            return _Result(_reported_metrics(speed, 5.0, speed))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_tree(root)
            with open(SPLITS, "r", encoding="utf-8") as handle:
                split_payload = json.load(handle)
            split_payload["folds"] = dict(
                reversed(list(split_payload["folds"].items()))
            )
            reordered = root / "reordered-splits.json"
            with open(reordered, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(split_payload, handle, indent=2)
            original = run_cohort(
                root, config_path=CONFIG, splits_path=SPLITS,
                evaluator=evaluator,
            )
            reordered_result = run_cohort(
                root, config_path=CONFIG, splits_path=reordered,
                evaluator=evaluator,
            )
        self.assertEqual(
            render_cohort_json(original), render_cohort_json(reordered_result)
        )

    def test_changed_analysis_window_cannot_claim_canonical_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp) / "config.json"
            with open(CONFIG, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            payload["timing"]["evaluation_end_s"] = 49.0
            with open(changed, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, indent=2)
            with self.assertRaises(ValueError):
                run_cohort(Path(tmp), config_path=changed, splits_path=SPLITS)

    def test_checksum_verification_covers_archive_and_all_force_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = _make_tree(root)
            subjects = [
                subject
                for members in splits["folds"].values()
                for subject in members
            ]
            data_root = root / "Dataset"
            archive = data_root / "IMU_Data" / "IMU.tar.gz"
            with tarfile.open(archive, "w:gz") as handle:
                for path in sorted((data_root / "IMU_Data").glob("IMU_*/*.csv")):
                    handle.add(path, arcname=path.relative_to(data_root).as_posix())
            archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
            empty_hash = hashlib.sha256(b"").hexdigest()
            checksum_path = root / "SHA256SUMS.txt"
            with open(checksum_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("{}  Dataset/IMU_Data/IMU.tar.gz\n".format(archive_hash))
                for path in sorted((data_root / "FP_Data").glob("*.csv")):
                    handle.write("{}  {}\n".format(empty_hash, path.relative_to(root).as_posix()))
            checksum_hash = hashlib.sha256(checksum_path.read_bytes()).hexdigest()
            trials, failures = discover_cohort(
                root, subjects, [0.5, 0.75, 1.0]
            )
            with mock.patch(
                "biomech_teleop.evaluation.physionet_cohort.OFFICIAL_CHECKSUM_MANIFEST_SHA256",
                checksum_hash,
            ):
                payload = _verify_inputs(
                    root,
                    checksum_path,
                    trials,
                    {
                        "integrity": {
                            "imu_tar_gz_sha256": archive_hash,
                            "official_sha256_manifest_sha256": checksum_hash,
                        }
                    }
                )

        self.assertFalse(failures)
        self.assertEqual(payload["status"], "verified")
        self.assertEqual(payload["imu_archive_verified_count"], 1)
        self.assertEqual(payload["extracted_imu_joint_files_verified_count"], 162)
        self.assertEqual(payload["force_plate_files_verified_count"], 162)
        self.assertEqual(payload["verified_file_count"], 325)

    def test_train_only_selection_aggregation_failures_and_privacy(self):
        calls = []

        with open(SPLITS, "r", encoding="utf-8") as handle:
            split_payload = json.load(handle)
        fold0_subjects = set(split_payload["folds"]["fold0"])

        def evaluator(_joint, force, **kwargs):
            subject, speed = _ids_from_paths(force)
            frequency = kwargs["freq_hz0"]
            tau = kwargs["dc_tau"]
            calls.append((subject, speed, frequency, tau))
            # Fold-zero holdouts strongly prefer 0.7. If their outcomes leak
            # into fold-zero tuning, they overturn the 0.9 training optimum.
            if subject in fold0_subjects:
                cadence = 10000.0 * abs(frequency - 0.7)
            else:
                cadence = 10.0 * abs(frequency - 0.9)
            phase = 3.0 + 2.0 * abs(tau - 1.0)
            return _Result(_reported_metrics(cadence + speed / 1000.0, phase, speed))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_tree(root, missing=("S1", 0.75))
            payload = run_cohort(
                root,
                config_path=CONFIG,
                splits_path=SPLITS,
                evaluator=evaluator,
            )

        self.assertEqual(payload["execution_scope"], "synthetic_contract")
        self.assertFalse(payload["protocol_compliant"])
        self.assertEqual(payload["status"], "completed_with_failures")
        self.assertEqual(payload["discovery"]["expected_trial_count"], 162)
        self.assertEqual(payload["discovery"]["paired_trial_count"], 161)
        self.assertEqual(payload["discovery"]["failed_trial_count"], 1)
        self.assertEqual(payload["summary"]["expected_trial_count"], 162)
        self.assertEqual(payload["summary"]["failed_trial_count"], 1)
        self.assertEqual(set(payload["summary"]["by_speed"]), {"0.5", "0.75", "1.0"})
        self.assertTrue(
            all(
                bucket["participant_bootstrap"]["intervals"]["cadence_mae_spm"]
                for bucket in payload["summary"]["by_speed"].values()
            )
        )
        self.assertTrue(
            all("subjects" not in fold["evaluation"]["aggregate"] for fold in payload["folds"])
        )
        self.assertEqual(
            payload["folds"][0]["selection"]["selected_parameters"],
            {"freq_hz0": 0.9, "dc_tau": 1.0},
        )

        # The first evaluation of a fold-zero subject is the untouched fold
        # evaluation and therefore uses only the selected pair. Other pairs may
        # appear later when that subject legitimately trains another outer fold.
        first_fold0_call = next(call for call in calls if call[0] in fold0_subjects)
        self.assertEqual(first_fold0_call[2:], (0.9, 1.0))

        self.assertEqual(
            sum(
                fold["evaluation"]["failure_counts"].get(
                    "missing_force_plate_file", 0
                )
                for fold in payload["folds"]
            ),
            1,
        )
        self.assertEqual(
            payload["summary"]["participant_bootstrap"]["intervals"]
            ["cadence_mae_spm"]["successful_resamples"],
            payload["summary"]["participant_bootstrap"]["resamples"],
        )

        rendered = render_cohort_json(payload)
        self.assertEqual(rendered, render_cohort_json(payload))
        json.loads(rendered)
        self.assertFalse(any(_is_absolute_string(item) for item in _walk(payload)))
        self.assertFalse("Joint_Angles" in rendered)
        for forbidden in (
            '"subject_id"', '"training_subject_ids"', '"test_subject_ids"',
            '"subjects"', '"trials"', '"failures"',
        ):
            self.assertNotIn(forbidden, rendered)

    def test_canonical_run_fails_closed_before_unverified_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_tree(root)
            payload = run_cohort(root, config_path=CONFIG, splits_path=SPLITS)

        self.assertEqual(payload["status"], "input_integrity_failed")
        self.assertFalse(payload["protocol_compliant"])
        self.assertFalse(payload["evaluation_started"])
        self.assertEqual(
            payload["input_integrity"]["failure_code"],
            "checksum_manifest_not_found",
        )

    def test_missing_expected_pair_fails_before_integrity_or_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_tree(root, missing=("S1", 0.75))
            payload = run_cohort(root, config_path=CONFIG, splits_path=SPLITS)
        self.assertEqual(payload["status"], "input_integrity_failed")
        self.assertFalse(payload["evaluation_started"])
        self.assertEqual(
            payload["input_integrity"]["failure_code"],
            "incomplete_canonical_cohort",
        )

    def test_parameter_specific_failure_cannot_win_by_dropping_a_trial(self):
        def evaluator(_joint, force, **kwargs):
            subject, speed = _ids_from_paths(force)
            if subject == "S1" and kwargs["freq_hz0"] == 0.7:
                raise ValueError("synthetic parameter-specific failure")
            return _Result(_reported_metrics(speed, 5.0, speed))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_tree(root)
            payload = run_cohort(
                root,
                config_path=CONFIG,
                splits_path=SPLITS,
                evaluator=evaluator,
            )

        for fold in payload["folds"]:
            self.assertEqual(
                fold["selection"]["selected_parameters"],
                # When S1 is a test subject its outcome is unavailable during
                # selection, so the exact-tie winner remains the first pair.
                # Otherwise every 0.7 pair is ineligible for uniquely dropping
                # S1 and the first eligible frozen-grid pair is selected.
                {"freq_hz0": 0.7, "dc_tau": 0.5}
                if fold["fold"] == "fold3"
                else {"freq_hz0": 0.9, "dc_tau": 0.5},
            )
        self.assertEqual(payload["status"], "completed_with_failures")
        self.assertTrue(math.isfinite(payload["summary"]["metrics"]["cadence_mae_spm"]))
        rendered = render_cohort_json(payload)
        self.assertNotIn('"subject_id"', rendered)
        self.assertNotIn('"parameter_specific_failures"', rendered)


class TestCohortCli(NoNetworkMixin, unittest.TestCase):
    def test_cli_protects_implicit_split_and_dataset_manifest_outputs(self):
        from biomech_teleop.cli.physionet_cohort import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "splits.json"
            manifest = root / "manifest.json"
            config = root / "config.json"
            sentinel = '{"sentinel": true}\n'
            split.write_text(sentinel, encoding="utf-8")
            manifest.write_text(sentinel, encoding="utf-8")
            config.write_text(
                json.dumps(
                    {"dataset": {"splits": split.name, "manifest": manifest.name}}
                ),
                encoding="utf-8",
            )
            for target in (split, manifest):
                with self.subTest(target=target.name), mock.patch(
                    "biomech_teleop.cli.physionet_cohort.run_cohort"
                ) as run:
                    status = main(
                        [str(root / "unused-data"), "--config", str(config),
                         "--output", str(target)]
                    )
                    self.assertEqual(status, 2)
                    run.assert_not_called()
                    self.assertEqual(target.read_text(encoding="utf-8"), sentinel)

    def test_cli_writes_canonical_json(self):
        from biomech_teleop.cli.physionet_cohort import main

        payload = {"status": "ok", "execution_scope": "frozen_subject_held_out_cohort"}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "cohort.json"
            with mock.patch(
                "biomech_teleop.cli.physionet_cohort.run_cohort",
                return_value=payload,
            ):
                status = main(
                    ["unused", "--config", str(CONFIG), "--output", str(output)]
                )
            with open(output, "r", encoding="utf-8") as handle:
                rendered = handle.read()
        self.assertEqual(status, 0)
        self.assertEqual(rendered, render_cohort_json(payload))


if __name__ == "__main__":
    unittest.main()
