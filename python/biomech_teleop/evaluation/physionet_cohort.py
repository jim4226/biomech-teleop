"""Frozen subject-held-out cohort evaluation for the PhysioNet gait data.

The single-trial evaluator deliberately knows nothing about participant splits.
This module supplies that missing orchestration layer: it discovers the frozen
cohort, selects estimator parameters using training participants only, evaluates
each untouched outer fold, and emits derived metrics rather than sensor data.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from biomech_teleop.datasets.physionet_gait import (
    QCFailure,
    read_force_plate_csv,
    read_joint_angles_csv,
)
from biomech_teleop.evaluation.physionet_gait import evaluate_paths, evaluate_trial
import biomech_teleop.datasets.physionet_gait as dataset_reader_module
import biomech_teleop.evaluation.physionet_gait as trial_evaluator_module
import biomech_teleop.gait as gait_estimator_module


DEFAULT_CONFIG_PATH = Path("benchmarks/physionet_gait/config.json")
DEFAULT_SPLITS_PATH = Path("benchmarks/physionet_gait/splits_v1.json")
PHASE_METRIC = "calibrated_circular_phase_mae_percent_cycle"
FROZEN_CONFIG_CANONICAL_SHA256 = "bc0cbe7cd9360f11cb39d48a52cbade84ddc1cf2c8163a9452df07f89523bb4a"
FROZEN_SPLITS_CANONICAL_SHA256 = "a4c6e5874f6f4c208c09a897e3ebb0d04665ef008ad317655df52e928e3d79c6"
FROZEN_DATASET_MANIFEST_CANONICAL_SHA256 = "bb1946957a7b7906e47736f9314848b6d3a88f0df0e5adfefd42d38223b42de6"
OFFICIAL_CHECKSUM_MANIFEST_SHA256 = "d2e302605b86e264bb7b0d710c7e19214cd5bf487d2f1c70170f9fae4961c147"
FROZEN_FOLDS = {
    "fold0": ["S26", "S23", "S18", "S58", "S27", "S29", "S36", "S34", "S20", "S21", "S44"],
    "fold1": ["S15", "S5", "S52", "S49", "S46", "S40", "S25", "S37", "S6", "S41", "S53"],
    "fold2": ["S55", "S59", "S42", "S9", "S19", "S30", "S39", "S38", "S48", "S28", "S56"],
    "fold3": ["S51", "S47", "S1", "S10", "S7", "S54", "S17", "S13", "S22", "S16", "S12"],
    "fold4": ["S57", "S32", "S4", "S33", "S43", "S35", "S14", "S31", "S50", "S11"],
}


@dataclass(frozen=True)
class CohortTrial:
    """One expected participant/speed pair and its local input paths."""

    subject_id: str
    speed_m_s: float
    joint_angles_path: Path
    force_plate_path: Path


class InputIntegrityFailure(Exception):
    """Fail-closed raw-input verification error with path-free metadata."""

    def __init__(self, code: str, verified_count: int = 0):
        super().__init__(code)
        self.code = code
        self.verified_count = verified_count


def _normalise(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _subject_id(value: str) -> str:
    match = re.fullmatch(r"[sS](\d+)", value.strip())
    if not match:
        raise ValueError("Participant IDs must have the form S<number>.")
    return "S{}".format(int(match.group(1)))


def _speed_label(value: float) -> str:
    rendered = "{:.12g}".format(float(value))
    return rendered if "." in rendered else rendered + ".0"


def _read_json(path: Path) -> Mapping[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object in {}.".format(path.name))
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _protocol(
    config_path: Path,
    splits_path: Optional[Path],
) -> Tuple[Mapping[str, object], Mapping[str, object], Path]:
    config_path = Path(config_path)
    config = _read_json(config_path)
    if _canonical_json_sha256(config) != FROZEN_CONFIG_CANONICAL_SHA256:
        raise ValueError("The prespecified analysis plan configuration was changed.")
    if splits_path is None:
        configured = str(config.get("dataset", {}).get("splits", "splits_v1.json"))
        splits_path = config_path.parent / configured
    splits_path = Path(splits_path)
    splits = _read_json(splits_path)
    if _canonical_json_sha256(splits) != FROZEN_SPLITS_CANONICAL_SHA256:
        raise ValueError("The explicit frozen v1 split assignments were changed.")

    folds = splits.get("folds")
    if not isinstance(folds, dict) or len(folds) != 5:
        raise ValueError("The frozen protocol requires exactly five outer folds.")
    if folds != FROZEN_FOLDS:
        raise ValueError("The explicit frozen subject assignments were changed.")
    seen: List[str] = []
    for fold_name, members in folds.items():
        if not isinstance(fold_name, str) or not isinstance(members, list) or not members:
            raise ValueError("Every frozen fold must be a named, non-empty subject list.")
        canonical = [_subject_id(str(member)) for member in members]
        if len(set(canonical)) != len(canonical):
            raise ValueError("A subject appears twice within {}.".format(fold_name))
        seen.extend(canonical)
    if len(seen) != len(set(seen)):
        raise ValueError("A subject appears in more than one outer fold.")
    declared_subjects = int(splits.get("subject_count", len(seen)))
    if declared_subjects != len(seen):
        raise ValueError("Split subject_count does not match explicit fold assignments.")

    speeds = config.get("cohort", {}).get("speeds_m_s")
    if not isinstance(speeds, list) or not speeds:
        raise ValueError("config.json must declare cohort.speeds_m_s.")
    numeric_speeds = [float(value) for value in speeds]
    if len(set(numeric_speeds)) != len(numeric_speeds):
        raise ValueError("Cohort speeds must be unique.")

    grid = config.get("estimator", {}).get("parameter_grid", {})
    frequencies = grid.get("freq_hz0") if isinstance(grid, dict) else None
    taus = grid.get("dc_tau_s") if isinstance(grid, dict) else None
    if frequencies != [0.7, 0.9, 1.1] or taus != [0.5, 1.0, 2.0]:
        raise ValueError("The frozen v1 parameter grid was changed.")

    expected_trials = len(seen) * len(numeric_speeds)
    declared_trials = int(config.get("cohort", {}).get("trial_count", expected_trials))
    if declared_trials != expected_trials:
        raise ValueError("Cohort trial_count does not match subjects times speeds.")
    return config, splits, splits_path


def _dataset_directory(root: Path) -> Path:
    root = Path(root)
    nested = root / "Dataset"
    if (nested / "IMU_Data").is_dir() or (nested / "FP_Data").is_dir():
        return nested
    return root


def _checksum_manifest_path(dataset_root: Path, explicit: Optional[Path]) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise InputIntegrityFailure("checksum_manifest_not_found")
        return path
    root = Path(dataset_root)
    data_root = _dataset_directory(root)
    candidates = []
    for candidate in (
        root / "SHA256SUMS.txt",
        data_root / "SHA256SUMS.txt",
        data_root.parent / "SHA256SUMS.txt",
    ):
        if candidate.is_file() and candidate not in candidates:
            candidates.append(candidate)
    if len(candidates) != 1:
        code = "checksum_manifest_not_found" if not candidates else "ambiguous_checksum_manifest"
        raise InputIntegrityFailure(code)
    return candidates[0]


def _manifest_entries(path: Path) -> Mapping[str, str]:
    entries: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line in handle:
            match = re.fullmatch(r"\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*", line)
            if not match:
                continue
            name = match.group(2).replace("\\", "/")
            while name.startswith("./"):
                name = name[2:]
            normalized = name.casefold()
            checksum = match.group(1).casefold()
            if normalized in entries and entries[normalized] != checksum:
                raise InputIntegrityFailure("conflicting_checksum_entry")
            entries[normalized] = checksum
    if not entries:
        raise InputIntegrityFailure("empty_checksum_manifest")
    return entries


def _expected_checksum(
    path: Path,
    manifest_path: Path,
    data_root: Path,
    entries: Mapping[str, str],
) -> Optional[str]:
    candidates = []
    for base in (manifest_path.parent, data_root.parent, data_root):
        try:
            candidates.append(path.relative_to(base).as_posix().casefold())
        except ValueError:
            pass
    for candidate in candidates:
        if candidate in entries:
            return entries[candidate]
    suffixes = ["/" + candidate for candidate in candidates]
    matches = {
        checksum
        for name, checksum in entries.items()
        if any(name.endswith(suffix) for suffix in suffixes)
    }
    return next(iter(matches)) if len(matches) == 1 else None


def _verify_inputs(
    dataset_root: Path,
    checksum_manifest_path: Optional[Path],
    trials: Mapping[Tuple[str, float], CohortTrial],
    dataset_manifest: Mapping[str, object],
) -> Mapping[str, object]:
    """Verify canonical raw inputs before any metric-producing evaluation."""

    data_root = _dataset_directory(Path(dataset_root))
    manifest_path = _checksum_manifest_path(Path(dataset_root), checksum_manifest_path)
    manifest_hash = _sha256(manifest_path)
    official_manifest_hash = str(
        dataset_manifest.get("integrity", {}).get("official_sha256_manifest_sha256", "")
    ).casefold()
    if official_manifest_hash != OFFICIAL_CHECKSUM_MANIFEST_SHA256:
        raise InputIntegrityFailure("checksum_manifest_not_pinned")
    if manifest_hash != OFFICIAL_CHECKSUM_MANIFEST_SHA256:
        raise InputIntegrityFailure("checksum_manifest_hash_mismatch")
    entries = _manifest_entries(manifest_path)
    imu_archive = data_root / "IMU_Data" / "IMU.tar.gz"
    if not imu_archive.is_file():
        raise InputIntegrityFailure("imu_archive_not_found")
    expected_imu = _expected_checksum(imu_archive, manifest_path, data_root, entries)
    official_imu = str(dataset_manifest.get("integrity", {}).get("imu_tar_gz_sha256", "")).casefold()
    if not expected_imu or expected_imu != official_imu:
        raise InputIntegrityFailure("imu_archive_checksum_not_official")
    if _sha256(imu_archive) != expected_imu:
        raise InputIntegrityFailure("imu_archive_checksum_mismatch")

    verified = 1
    expected_joint_paths = {
        key: trial.joint_angles_path for key, trial in trials.items()
    }
    archive_joint_hashes: Dict[Tuple[str, float], str] = {}
    archive_pattern = re.compile(
        r"(?:^|/)imu_(s\d+)_(\d+(?:\.\d+)?)/joint[ _]angles[ _]zxy\.csv$",
        re.IGNORECASE,
    )
    try:
        with tarfile.open(imu_archive, mode="r|gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                match = archive_pattern.search(member.name.replace("\\", "/"))
                if not match:
                    continue
                subject = _subject_id(match.group(1))
                speed = _matches_speed(float(match.group(2)), tuple(key[1] for key in expected_joint_paths))
                key = (subject, speed) if speed is not None else None
                if key not in expected_joint_paths:
                    continue
                if key in archive_joint_hashes:
                    raise InputIntegrityFailure("ambiguous_imu_archive_member", verified)
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise InputIntegrityFailure("unreadable_imu_archive_member", verified)
                digest = hashlib.sha256()
                for chunk in iter(lambda: extracted.read(1024 * 1024), b""):
                    digest.update(chunk)
                archive_joint_hashes[key] = digest.hexdigest()
    except (OSError, tarfile.TarError):
        raise InputIntegrityFailure("invalid_imu_archive", verified)
    if set(archive_joint_hashes) != set(expected_joint_paths):
        raise InputIntegrityFailure("imu_archive_member_missing", verified)
    for key in sorted(expected_joint_paths, key=lambda item: (int(item[0][1:]), item[1])):
        if _sha256(expected_joint_paths[key]) != archive_joint_hashes[key]:
            raise InputIntegrityFailure("extracted_imu_checksum_mismatch", verified)
        verified += 1

    force_paths = sorted(
        {trial.force_plate_path for trial in trials.values()},
        key=lambda path: path.as_posix().casefold(),
    )
    for force_path in force_paths:
        expected = _expected_checksum(force_path, manifest_path, data_root, entries)
        if expected is None:
            raise InputIntegrityFailure("force_plate_checksum_missing", verified)
        if _sha256(force_path) != expected:
            raise InputIntegrityFailure("force_plate_checksum_mismatch", verified)
        verified += 1
    return {
        "status": "verified",
        "checksum_manifest_sha256": manifest_hash,
        "imu_archive_verified_count": 1,
        "extracted_imu_joint_files_verified_count": len(expected_joint_paths),
        "force_plate_files_verified_count": len(force_paths),
        "verified_file_count": verified,
    }


def _parse_trial_directory(path: Path, stop: Path) -> Optional[Tuple[str, float]]:
    pattern = re.compile(r"^imu_(s\d+)_(\d+(?:\.\d+)?)$", re.IGNORECASE)
    for parent in path.parents:
        match = pattern.fullmatch(parent.name)
        if match:
            return _subject_id(match.group(1)), float(match.group(2))
        if parent == stop:
            break
    return None


def _matches_speed(candidate: float, expected: Sequence[float]) -> Optional[float]:
    for speed in expected:
        if math.isclose(candidate, speed, rel_tol=0.0, abs_tol=1e-12):
            return speed
    return None


def _discovery_failure(
    code: str,
    message: str,
    subject_id: str,
    speed: float,
    **details: object
) -> Dict[str, object]:
    payload_details = {"subject_id": subject_id, "speed_m_s": speed}
    payload_details.update(details)
    return {
        "status": "failed",
        "stage": "discovery",
        "subject_id": subject_id,
        "speed_m_s": speed,
        "failure": {"code": code, "message": message, "details": payload_details},
    }


def discover_cohort(
    dataset_root: Path,
    subject_ids: Sequence[str],
    speeds_m_s: Sequence[float],
) -> Tuple[Mapping[Tuple[str, float], CohortTrial], Mapping[Tuple[str, float], Mapping[str, object]]]:
    """Discover expected pairs without reading or serializing sensor samples."""

    data_root = _dataset_directory(Path(dataset_root))
    imu_root = data_root / "IMU_Data"
    force_root = data_root / "FP_Data"
    expected_subjects = {_subject_id(value) for value in subject_ids}
    speeds = tuple(float(value) for value in speeds_m_s)

    imu_matches: Dict[Tuple[str, float], List[Path]] = {}
    if imu_root.is_dir():
        for path in sorted(imu_root.rglob("*"), key=lambda item: item.as_posix().casefold()):
            if not path.is_file() or path.suffix.casefold() != ".csv":
                continue
            if _normalise(path.stem) != "jointangleszxy":
                continue
            parsed = _parse_trial_directory(path, imu_root)
            if parsed is None:
                continue
            subject, parsed_speed = parsed
            speed = _matches_speed(parsed_speed, speeds)
            if subject in expected_subjects and speed is not None:
                imu_matches.setdefault((subject, speed), []).append(path)

    force_matches: Dict[Tuple[str, float], List[Path]] = {}
    force_pattern = re.compile(r"^fp_(s\d+)_(\d+(?:\.\d+)?)\.csv$", re.IGNORECASE)
    if force_root.is_dir():
        for path in sorted(force_root.rglob("*"), key=lambda item: item.as_posix().casefold()):
            if not path.is_file():
                continue
            match = force_pattern.fullmatch(path.name)
            if not match:
                continue
            subject = _subject_id(match.group(1))
            speed = _matches_speed(float(match.group(2)), speeds)
            if subject in expected_subjects and speed is not None:
                force_matches.setdefault((subject, speed), []).append(path)

    trials: Dict[Tuple[str, float], CohortTrial] = {}
    failures: Dict[Tuple[str, float], Mapping[str, object]] = {}
    for subject in subject_ids:
        subject = _subject_id(subject)
        for speed in speeds:
            key = (subject, speed)
            imu = imu_matches.get(key, [])
            force = force_matches.get(key, [])
            if len(imu) != 1 or len(force) != 1:
                if not imu:
                    code = "missing_imu_file"
                    message = "No Joint Angles ZXY CSV was found for the expected trial."
                elif len(imu) > 1:
                    code = "ambiguous_imu_file"
                    message = "More than one Joint Angles ZXY CSV matches the expected trial."
                elif not force:
                    code = "missing_force_plate_file"
                    message = "No force-plate CSV was found for the expected trial."
                else:
                    code = "ambiguous_force_plate_file"
                    message = "More than one force-plate CSV matches the expected trial."
                failures[key] = _discovery_failure(
                    code,
                    message,
                    subject,
                    speed,
                    imu_match_count=len(imu),
                    force_plate_match_count=len(force),
                )
                continue
            trials[key] = CohortTrial(subject, speed, imu[0], force[0])
    return trials, failures


def _looks_absolute(value: str) -> bool:
    return (
        os.path.isabs(value)
        or PureWindowsPath(value).is_absolute()
        or PurePosixPath(value).is_absolute()
    )


def _sanitise(value: object, key: str = "") -> object:
    """Make exception metadata JSON-safe and remove machine-local paths."""

    if isinstance(value, Mapping):
        return {str(item_key): _sanitise(item, str(item_key)) for item_key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitise(item, key) for item in value]
    if isinstance(value, Path):
        return value.name
    if isinstance(value, str):
        if "path" in key.casefold() or "file" in key.casefold() or _looks_absolute(value):
            return PureWindowsPath(value).name or PurePosixPath(value).name
        return value
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value)


def _failed_trial(
    trial: CohortTrial,
    stage: str,
    failure: Mapping[str, object],
) -> Dict[str, object]:
    return {
        "status": "failed",
        "stage": stage,
        "subject_id": trial.subject_id,
        "speed_m_s": trial.speed_m_s,
        "failure": _sanitise(failure),
    }


def _evaluate_trial_record(
    trial: CohortTrial,
    parameters: Mapping[str, float],
    evaluator: Callable[..., object],
    evaluation_options: Mapping[str, object],
    metric_names: Sequence[str],
) -> Dict[str, object]:
    kwargs = dict(evaluation_options)
    kwargs.update(parameters)
    try:
        result = evaluator(trial.joint_angles_path, trial.force_plate_path, **kwargs)
        payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)  # type: ignore[arg-type]
        if payload.get("status") != "ok":
            failure = payload.get("failure") or {
                "code": "evaluation_failed",
                "message": "The trial evaluator returned a non-ok status.",
                "details": {},
            }
            return _failed_trial(trial, "evaluation", failure)
        source_metrics = payload.get("metrics", {})
        metrics: Dict[str, float] = {}
        missing: List[str] = []
        for name in metric_names:
            if name == "trial_qc_pass_rate":
                continue
            value = source_metrics.get(name) if isinstance(source_metrics, Mapping) else None
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
                missing.append(name)
            else:
                metrics[name] = float(value)
        if missing:
            return _failed_trial(
                trial,
                "evaluation",
                {
                    "code": "missing_metric",
                    "message": "The trial evaluator omitted a required finite metric.",
                    "details": {"metrics": sorted(missing)},
                },
            )
        return {
            "status": "ok",
            "subject_id": trial.subject_id,
            "speed_m_s": trial.speed_m_s,
            "metrics": metrics,
        }
    except QCFailure as failure:
        return _failed_trial(trial, "evaluation", failure.to_dict())
    except Exception as failure:
        return _failed_trial(
            trial,
            "evaluation",
            {
                "code": "evaluation_error",
                "message": "{} during trial evaluation.".format(type(failure).__name__),
                "details": {},
            },
        )


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return sum(finite) / len(finite) if finite else None


def _subject_record(
    subject_id: str,
    speeds: Sequence[float],
    records: Mapping[Tuple[str, float], Mapping[str, object]],
    metric_names: Sequence[str],
    include_trials: bool,
) -> Dict[str, object]:
    trials = [records[(subject_id, speed)] for speed in speeds]
    passed = [trial for trial in trials if trial.get("status") == "ok"]
    metrics: Dict[str, Optional[float]] = {}
    for metric in metric_names:
        if metric == "trial_qc_pass_rate":
            metrics[metric] = len(passed) / len(trials) if trials else None
        else:
            metrics[metric] = _mean(
                trial.get("metrics", {}).get(metric)  # type: ignore[union-attr]
                for trial in passed
            )
    result: Dict[str, object] = {
        "subject_id": subject_id,
        "expected_trial_count": len(trials),
        "passed_trial_count": len(passed),
        "failed_trial_count": len(trials) - len(passed),
        "metrics": metrics,
    }
    if include_trials:
        result["trials"] = trials
    return result


def _aggregate_records(
    subject_ids: Sequence[str],
    speeds: Sequence[float],
    records: Mapping[Tuple[str, float], Mapping[str, object]],
    metric_names: Sequence[str],
    *,
    include_subjects: bool,
) -> Dict[str, object]:
    subjects = [
        _subject_record(subject, speeds, records, metric_names, include_subjects)
        for subject in subject_ids
    ]
    metrics: Dict[str, Optional[float]] = {}
    counts: Dict[str, int] = {}
    for metric in metric_names:
        values = [subject["metrics"].get(metric) for subject in subjects]  # type: ignore[union-attr]
        finite = [float(value) for value in values if value is not None]
        metrics[metric] = sum(finite) / len(finite) if finite else None
        counts[metric] = len(finite)
    result: Dict[str, object] = {
        "subject_count": len(subjects),
        "expected_trial_count": sum(int(item["expected_trial_count"]) for item in subjects),
        "passed_trial_count": sum(int(item["passed_trial_count"]) for item in subjects),
        "failed_trial_count": sum(int(item["failed_trial_count"]) for item in subjects),
        "metrics": metrics,
        "metric_subject_counts": counts,
    }
    if include_subjects:
        result["subjects"] = subjects
    return result


def _failure_list(records: Mapping[Tuple[str, float], Mapping[str, object]]) -> List[Mapping[str, object]]:
    return [
        records[key]
        for key in sorted(records, key=lambda item: (int(item[0][1:]), item[1]))
        if records[key].get("status") != "ok"
    ]


def _failure_counts(failures: Sequence[Mapping[str, object]]) -> Mapping[str, int]:
    counts: Dict[str, int] = {}
    for record in failures:
        failure = record.get("failure", {})
        code = str(failure.get("code", "unknown_failure")) if isinstance(failure, Mapping) else "unknown_failure"
        counts[code] = counts.get(code, 0) + 1
    return {key: counts[key] for key in sorted(counts)}


def _evaluation_options(config: Mapping[str, object]) -> Mapping[str, object]:
    timing = config["timing"]
    events = config["force_event_detection"]
    return {
        "side": "right",
        "calibration_start_s": float(timing["calibration_start_s"]),
        "calibration_s": float(timing["calibration_end_s"]),
        "score_start_s": float(timing["evaluation_start_s"]),
        "score_end_s": float(timing["evaluation_end_s"]),
        "lowpass_hz": float(events["lowpass_hz"]),
        "high_threshold_fraction": float(events["contact_on_fraction_of_load"]),
        "release_threshold_fraction": float(events["contact_off_fraction_of_load"]),
        "min_contact_s": float(events["minimum_contact_s"]),
        "min_swing_s": float(events["minimum_swing_s"]),
        "refractory_s": float(events["refractory_s"]),
        "max_kinematics_gap_s": float(timing["max_kinematics_gap_s"]),
        "minimum_calibration_resultant_length": float(
            timing["minimum_calibration_resultant_length"]
        ),
    }


def _records_for(
    subject_ids: Sequence[str],
    speeds: Sequence[float],
    trials: Mapping[Tuple[str, float], CohortTrial],
    discovery_failures: Mapping[Tuple[str, float], Mapping[str, object]],
    parameters: Mapping[str, float],
    evaluator: Callable[..., object],
    options: Mapping[str, object],
    metric_names: Sequence[str],
    cache: Dict[Tuple[str, float, float, float], Mapping[str, object]],
) -> Mapping[Tuple[str, float], Mapping[str, object]]:
    records: Dict[Tuple[str, float], Mapping[str, object]] = {}
    frequency = float(parameters["freq_hz0"])
    tau = float(parameters["dc_tau"])
    for subject in subject_ids:
        for speed in speeds:
            key = (subject, speed)
            if key in discovery_failures:
                records[key] = discovery_failures[key]
                continue
            cache_key = (subject, speed, frequency, tau)
            if cache_key not in cache:
                cache[cache_key] = _evaluate_trial_record(
                    trials[key], parameters, evaluator, options, metric_names
                )
            records[key] = cache[cache_key]
    return records


def _precompute_canonical_records(
    trials: Mapping[Tuple[str, float], CohortTrial],
    grid: Sequence[Mapping[str, float]],
    options: Mapping[str, object],
    metric_names: Sequence[str],
    *,
    sample_rate_kinematics: float,
    sample_rate_force: float,
) -> Dict[Tuple[str, float, float, float], Mapping[str, object]]:
    """Parse one verified trial once, evaluate its nine pairs, then release it."""

    cache: Dict[Tuple[str, float, float, float], Mapping[str, object]] = {}
    for key in sorted(trials, key=lambda item: (int(item[0][1:]), item[1])):
        trial = trials[key]
        load_failure: Optional[Mapping[str, object]] = None
        kinematics = force_plate = None
        try:
            kinematics = read_joint_angles_csv(
                trial.joint_angles_path,
                sample_rate_hz=sample_rate_kinematics,
                side=str(options.get("side", "right")),
            )
            force_plate = read_force_plate_csv(
                trial.force_plate_path,
                sample_rate_hz=sample_rate_force,
            )
        except QCFailure as failure:
            load_failure = _failed_trial(trial, "loading", failure.to_dict())
        except (OSError, ValueError, TypeError) as failure:
            load_failure = _failed_trial(
                trial,
                "loading",
                {
                    "code": "input_loading_error",
                    "message": "{} during verified trial loading.".format(
                        type(failure).__name__
                    ),
                    "details": {},
                },
            )

        for parameters in grid:
            cache_key = (
                trial.subject_id,
                trial.speed_m_s,
                float(parameters["freq_hz0"]),
                float(parameters["dc_tau"]),
            )
            if load_failure is not None:
                cache[cache_key] = load_failure
                continue

            def loaded_evaluator(_joint_path, _force_path, **kwargs):
                return evaluate_trial(kinematics, force_plate, **kwargs)

            cache[cache_key] = _evaluate_trial_record(
                trial,
                parameters,
                loaded_evaluator,
                options,
                metric_names,
            )
        # The next iteration overwrites the only local references to raw arrays.
        kinematics = force_plate = None
    return cache


def _parameter_grid(config: Mapping[str, object]) -> List[Mapping[str, float]]:
    grid = config["estimator"]["parameter_grid"]
    return [
        {"freq_hz0": float(frequency), "dc_tau": float(tau)}
        for frequency in grid["freq_hz0"]
        for tau in grid["dc_tau_s"]
    ]


def _select_parameters(
    train_subjects: Sequence[str],
    speeds: Sequence[float],
    trials: Mapping[Tuple[str, float], CohortTrial],
    discovery_failures: Mapping[Tuple[str, float], Mapping[str, object]],
    grid: Sequence[Mapping[str, float]],
    primary_metric: str,
    metric_names: Sequence[str],
    evaluator: Callable[..., object],
    options: Mapping[str, object],
    cache: Dict[Tuple[str, float, float, float], Mapping[str, object]],
) -> Tuple[Optional[Mapping[str, float]], Mapping[str, object]]:
    candidate_records: List[Mapping[Tuple[str, float], Mapping[str, object]]] = []
    for grid_index, parameters in enumerate(grid):
        candidate_records.append(
            _records_for(
                train_subjects, speeds, trials, discovery_failures, parameters,
                evaluator, options, metric_names, cache,
            )
        )

    expected_keys = [(subject, speed) for subject in train_subjects for speed in speeds]
    common_pass_keys = {
        key for key in expected_keys
        if all(records[key].get("status") == "ok" for records in candidate_records)
    }
    any_pass_keys = {
        key for key in expected_keys
        if any(records[key].get("status") == "ok" for records in candidate_records)
    }

    candidates: List[Dict[str, object]] = []
    for grid_index, (parameters, records) in enumerate(zip(grid, candidate_records)):
        # Every pair is scored on the same trials. A candidate that uniquely
        # drops a hard trial is ineligible rather than being rewarded by a
        # lower mean over an easier subset. Failures shared by every candidate
        # remain explicit data-QC failures and outside the common objective set.
        objective_records = {
            key: records[key]
            for key in expected_keys
            if key in common_pass_keys
        }
        subject_metrics: Dict[str, Dict[str, Optional[float]]] = {}
        for subject in train_subjects:
            subject_metrics[subject] = {}
            for metric in (primary_metric, PHASE_METRIC):
                subject_metrics[subject][metric] = _mean(
                    objective_records[(subject, speed)]["metrics"].get(metric)  # type: ignore[union-attr]
                    for speed in speeds
                    if (subject, speed) in objective_records
                )
        primary = _mean(item[primary_metric] for item in subject_metrics.values())
        phase = _mean(item[PHASE_METRIC] for item in subject_metrics.values())
        objective_subject_count = sum(
            1 for item in subject_metrics.values()
            if item[primary_metric] is not None and item[PHASE_METRIC] is not None
        )
        parameter_specific_failures = sorted(
            key for key in any_pass_keys
            if records[key].get("status") != "ok"
        )
        selectable = (
            primary is not None
            and phase is not None
            and not parameter_specific_failures
        )
        aggregate = _aggregate_records(
            train_subjects, speeds, records, metric_names, include_subjects=False
        )
        failures = _failure_list(records)
        candidates.append(
            {
                "grid_index": grid_index,
                "parameters": dict(parameters),
                "selectable": selectable,
                "participant_macro": {
                    primary_metric: primary,
                    PHASE_METRIC: phase,
                },
                "common_objective_trial_count": len(common_pass_keys),
                "common_objective_subject_count": objective_subject_count,
                "parameter_specific_failure_count": len(parameter_specific_failures),
                "parameter_specific_failures": [
                    {"subject_id": subject, "speed_m_s": speed}
                    for subject, speed in parameter_specific_failures
                ],
                "expected_trial_count": aggregate["expected_trial_count"],
                "passed_trial_count": aggregate["passed_trial_count"],
                "failed_trial_count": aggregate["failed_trial_count"],
                "trial_qc_pass_rate": aggregate["metrics"].get("trial_qc_pass_rate"),  # type: ignore[union-attr]
                "failure_counts": _failure_counts(failures),
                "failures": failures,
            }
        )

    selectable = [candidate for candidate in candidates if candidate["selectable"]]
    selected: Optional[Mapping[str, float]] = None
    selected_index: Optional[int] = None
    if selectable:
        # min() is stable, so an exact two-metric tie preserves the frozen grid
        # order rather than introducing an unspecified tertiary objective.
        winner = min(
            selectable,
            key=lambda candidate: (
                candidate["participant_macro"][primary_metric],  # type: ignore[index]
                candidate["participant_macro"][PHASE_METRIC],  # type: ignore[index]
            ),
        )
        selected = dict(winner["parameters"])  # type: ignore[arg-type]
        selected_index = int(winner["grid_index"])
    return selected, {
        "training_subject_count": len(train_subjects),
        "objective": [
            "minimize_participant_macro_{}".format(primary_metric),
            "break_ties_with_participant_macro_{}".format(PHASE_METRIC),
        ],
        "comparison_set_policy": "trials_passing_all_parameter_pairs",
        "parameter_failure_policy": "candidate_ineligible_if_a_trial_passes_any_other_pair",
        "common_objective_trial_count": len(common_pass_keys),
        "exact_tie_policy": "first_parameter_pair_in_frozen_grid_order",
        "selected_grid_index": selected_index,
        "selected_parameters": selected,
        "candidates": candidates,
    }


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _bootstrap_intervals(
    subject_metrics: Sequence[Mapping[str, Optional[float]]],
    metric_names: Sequence[str],
    *,
    resamples: int,
    confidence_level: float,
    seed: int,
) -> Mapping[str, object]:
    if not subject_metrics or resamples <= 0:
        return {}
    rng = random.Random(seed)
    draws: Dict[str, List[float]] = {name: [] for name in metric_names}
    count = len(subject_metrics)
    for _ in range(resamples):
        sampled = [subject_metrics[rng.randrange(count)] for _ in range(count)]
        for metric in metric_names:
            value = _mean(item.get(metric) for item in sampled)
            if value is not None:
                draws[metric].append(value)
    tail = (1.0 - confidence_level) / 2.0
    intervals: Dict[str, object] = {}
    for metric in metric_names:
        values = draws[metric]
        intervals[metric] = (
            {
                "lower": _percentile(values, tail),
                "upper": _percentile(values, 1.0 - tail),
                "successful_resamples": len(values),
            }
            if values else None
        )
    return intervals


def _summary(
    folds: Sequence[Mapping[str, object]],
    speeds: Sequence[float],
    metric_names: Sequence[str],
    config: Mapping[str, object],
    splits: Mapping[str, object],
) -> Mapping[str, object]:
    metrics: Dict[str, Optional[float]] = {}
    counts: Dict[str, int] = {}
    for metric in metric_names:
        weighted_values: List[Tuple[float, int]] = []
        for fold in folds:
            aggregate = fold["evaluation"]["aggregate"]  # type: ignore[index]
            value = aggregate["metrics"].get(metric)
            weight = int(aggregate["metric_subject_counts"].get(metric, 0))
            if value is not None and weight:
                weighted_values.append((float(value), weight))
        denominator = sum(weight for _value, weight in weighted_values)
        metrics[metric] = (
            sum(value * weight for value, weight in weighted_values) / denominator
            if denominator else None
        )
        counts[metric] = denominator

    bootstrap = config.get("evaluation", {}).get("bootstrap", {})
    confidence = float(bootstrap.get("confidence_level", 0.95))
    resamples = int(bootstrap.get("resamples", 0))
    seed = int(
        bootstrap.get(
            "seed", splits.get("generation", {}).get("seed", 4226)
        )
    )

    by_speed: Dict[str, object] = {}
    for speed in speeds:
        label = _speed_label(speed)
        speed_metrics: Dict[str, Optional[float]] = {}
        speed_counts: Dict[str, int] = {}
        for metric in metric_names:
            weighted_values = []
            for fold in folds:
                aggregate = fold["evaluation"]["by_speed"][label]  # type: ignore[index]
                value = aggregate["metrics"].get(metric)
                weight = int(aggregate["metric_subject_counts"].get(metric, 0))
                if value is not None and weight:
                    weighted_values.append((float(value), weight))
            denominator = sum(weight for _value, weight in weighted_values)
            speed_metrics[metric] = (
                sum(value * weight for value, weight in weighted_values) / denominator
                if denominator else None
            )
            speed_counts[metric] = denominator
        speed_subject_metrics: List[Mapping[str, Optional[float]]] = []
        ordered_subjects = sorted(
            (
                subject
                for fold in folds
                for subject in fold["evaluation"]["aggregate"]["subjects"]  # type: ignore[index]
            ),
            key=lambda subject: int(str(subject["subject_id"])[1:]),
        )
        for subject in ordered_subjects:
            matching = [
                trial for trial in subject["trials"]
                if math.isclose(
                    float(trial["speed_m_s"]), speed,
                    rel_tol=0.0, abs_tol=1e-12,
                )
            ]
            if len(matching) != 1:
                raise ValueError(
                    "Each held-out subject must have exactly one trial per frozen speed."
                )
            trial = matching[0]
            speed_subject_metrics.append(
                {
                    metric: (
                        1.0
                        if metric == "trial_qc_pass_rate"
                        and trial["status"] == "ok"
                        else 0.0
                        if metric == "trial_qc_pass_rate"
                        else trial.get("metrics", {}).get(metric)
                        if trial["status"] == "ok"
                        else None
                    )
                    for metric in metric_names
                }
            )
        by_speed[label] = {
            "metrics": speed_metrics,
            "metric_subject_counts": speed_counts,
            "participant_bootstrap": {
                "unit": "subject",
                "seed": seed,
                "resamples": resamples,
                "confidence_level": confidence,
                "intervals": _bootstrap_intervals(
                    speed_subject_metrics,
                    metric_names,
                    resamples=resamples,
                    confidence_level=confidence,
                    seed=seed,
                ),
            },
        }

    subject_metrics = [
        subject["metrics"]
        for subject in sorted(
            (
                subject
                for fold in folds
                for subject in fold["evaluation"]["aggregate"]["subjects"]  # type: ignore[index]
            ),
            key=lambda subject: int(str(subject["subject_id"])[1:]),
        )
    ]
    return {
        "aggregation_order": ["trials_to_subject", "subjects_to_outer_fold", "outer_folds_to_subject_macro_summary"],
        "fold_count": len(folds),
        "subject_count": sum(int(fold["evaluation"]["aggregate"]["subject_count"]) for fold in folds),  # type: ignore[index]
        "expected_trial_count": sum(int(fold["evaluation"]["aggregate"]["expected_trial_count"]) for fold in folds),  # type: ignore[index]
        "passed_trial_count": sum(int(fold["evaluation"]["aggregate"]["passed_trial_count"]) for fold in folds),  # type: ignore[index]
        "failed_trial_count": sum(int(fold["evaluation"]["aggregate"]["failed_trial_count"]) for fold in folds),  # type: ignore[index]
        "metrics": metrics,
        "metric_subject_counts": counts,
        "by_speed": by_speed,
        "participant_bootstrap": {
            "unit": "subject",
            "seed": seed,
            "resamples": resamples,
            "confidence_level": confidence,
            "intervals": _bootstrap_intervals(
                subject_metrics,
                metric_names,
                resamples=resamples,
                confidence_level=confidence,
                seed=seed,
            ),
        },
    }


def run_cohort(
    dataset_root: Path,
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    splits_path: Optional[Path] = None,
    checksum_manifest_path: Optional[Path] = None,
    evaluator: Optional[Callable[..., object]] = None,
) -> Mapping[str, object]:
    """Run the frozen five-fold benchmark and return deterministic JSON data.

    ``dataset_root`` may be either the directory containing ``Dataset`` or the
    ``Dataset`` directory itself. Absolute input paths are used only in memory.
    They never appear in the returned artifact.
    """

    config_path = Path(config_path)
    config, splits, resolved_splits_path = _protocol(config_path, splits_path)
    manifest_path = config_path.parent / str(config["dataset"]["manifest"])
    if not manifest_path.is_file():
        raise ValueError("The frozen dataset manifest is missing.")
    dataset_manifest = _read_json(manifest_path)
    if (
        _canonical_json_sha256(dataset_manifest)
        != FROZEN_DATASET_MANIFEST_CANONICAL_SHA256
    ):
        raise ValueError("The frozen dataset provenance manifest was changed.")
    canonical_evaluator = evaluator is None or evaluator is evaluate_paths
    evaluator = evaluator or evaluate_paths
    fold_mapping = splits["folds"]
    fold_names = sorted(FROZEN_FOLDS)
    all_subjects = [_subject_id(subject) for name in fold_names for subject in fold_mapping[name]]
    speeds = [float(value) for value in config["cohort"]["speeds_m_s"]]
    primary_metric = str(config["evaluation"]["primary_metric"])
    metric_names = [primary_metric] + [
        str(name) for name in config["evaluation"]["secondary_metrics"]
        if str(name) != primary_metric
    ]
    if PHASE_METRIC not in metric_names:
        raise ValueError("The frozen phase tiebreaker is missing from secondary_metrics.")

    trials, discovery_failures = discover_cohort(dataset_root, all_subjects, speeds)
    protocol_integrity = {
        "config_canonical_sha256": _canonical_json_sha256(config),
        "splits_canonical_sha256": _canonical_json_sha256(splits),
        "dataset_manifest_canonical_sha256": _canonical_json_sha256(
            dataset_manifest
        ),
        "cohort_runner_sha256": _sha256(Path(__file__)),
        "dataset_reader_sha256": _sha256(Path(dataset_reader_module.__file__)),
        "single_trial_evaluator_sha256": _sha256(Path(trial_evaluator_module.__file__)),
        "gait_estimator_sha256": _sha256(Path(gait_estimator_module.__file__)),
    }
    checksum_path: Optional[Path] = None
    if canonical_evaluator:
        try:
            if discovery_failures or len(trials) != len(all_subjects) * len(speeds):
                raise InputIntegrityFailure("incomplete_canonical_cohort")
            checksum_path = _checksum_manifest_path(
                Path(dataset_root), checksum_manifest_path
            )
            input_integrity = _verify_inputs(
                Path(dataset_root), checksum_path, trials, dataset_manifest
            )
        except InputIntegrityFailure as failure:
            integrity_payload: Dict[str, object] = {
                "status": "failed",
                "failure_code": failure.code,
                "verified_file_count": failure.verified_count,
            }
            if checksum_path is not None and checksum_path.is_file():
                integrity_payload["checksum_manifest_sha256"] = _sha256(checksum_path)
            return {
                "status": "input_integrity_failed",
                "execution_scope": "frozen_subject_held_out_cohort",
                "protocol_compliant": False,
                "analysis_plan_version": str(config["analysis_plan_version"]),
                "split_version": str(splits["split_version"]),
                "protocol_integrity": protocol_integrity,
                "input_integrity": integrity_payload,
                "evaluation_started": False,
                "privacy": {
                    "absolute_paths_included": False,
                    "raw_or_sample_level_data_included": False,
                },
            }
    else:
        input_integrity = {
            "status": "not_applicable_synthetic_contract",
            "verified_file_count": 0,
        }
    grid = _parameter_grid(config)
    options = _evaluation_options(config)
    cache: Dict[Tuple[str, float, float, float], Mapping[str, object]] = {}
    if canonical_evaluator:
        cache.update(
            _precompute_canonical_records(
                trials,
                grid,
                options,
                metric_names,
                sample_rate_kinematics=float(
                    config["signals"]["imu"]["sampling_hz"]
                ),
                sample_rate_force=float(
                    config["signals"]["force_plate"]["sampling_hz"]
                ),
            )
        )
    folds: List[Mapping[str, object]] = []

    for fold_name in fold_names:
        test_subjects = [_subject_id(subject) for subject in fold_mapping[fold_name]]
        test_set = set(test_subjects)
        train_subjects = [subject for subject in all_subjects if subject not in test_set]
        selected, selection = _select_parameters(
            train_subjects, speeds, trials, discovery_failures, grid,
            primary_metric, metric_names, evaluator, options, cache,
        )
        if selected is None:
            test_records = {
                (subject, speed): {
                    "status": "failed",
                    "stage": "selection",
                    "subject_id": subject,
                    "speed_m_s": speed,
                    "failure": {
                        "code": "no_selectable_parameters",
                        "message": "No parameter pair produced both selection metrics on the training subjects.",
                        "details": {},
                    },
                }
                for subject in test_subjects
                for speed in speeds
            }
        else:
            test_records = _records_for(
                test_subjects, speeds, trials, discovery_failures, selected,
                evaluator, options, metric_names, cache,
            )
        aggregate = _aggregate_records(
            test_subjects, speeds, test_records, metric_names, include_subjects=True
        )
        by_speed = {
            _speed_label(speed): _aggregate_records(
                test_subjects, [speed], test_records, metric_names, include_subjects=False
            )
            for speed in speeds
        }
        failures = _failure_list(test_records)
        folds.append(
            {
                "fold": fold_name,
                "training_subject_ids": train_subjects,
                "test_subject_ids": test_subjects,
                "selection": selection,
                "evaluation": {
                    "parameters": selected,
                    "aggregate": aggregate,
                    "by_speed": by_speed,
                    "failure_counts": _failure_counts(failures),
                    "failures": failures,
                },
            }
        )

    summary = _summary(folds, speeds, metric_names, config, splits)
    completed_with_failures = bool(discovery_failures) or any(
        fold["selection"]["selected_parameters"] is None  # type: ignore[index]
        or int(fold["evaluation"]["aggregate"]["failed_trial_count"]) > 0  # type: ignore[index]
        for fold in folds
    )
    public_folds: List[Mapping[str, object]] = []
    for fold in folds:
        evaluation = dict(fold["evaluation"])
        aggregate = dict(evaluation["aggregate"])
        # Participant/trial records are used transiently to compute frozen
        # aggregates and bootstrap intervals, but are not published.
        aggregate.pop("subjects", None)
        evaluation["aggregate"] = aggregate
        evaluation.pop("failures", None)
        selection = dict(fold["selection"])
        selection["candidates"] = [
            {
                key: value for key, value in candidate.items()
                if key not in {"failures", "parameter_specific_failures"}
            }
            for candidate in selection.get("candidates", [])
        ]
        public_fold = dict(fold)
        public_fold.pop("training_subject_ids", None)
        public_fold.pop("test_subject_ids", None)
        public_fold["selection"] = selection
        public_fold["evaluation"] = evaluation
        public_folds.append(public_fold)
    return {
        "status": "completed_with_failures" if completed_with_failures else "ok",
        "execution_scope": (
            "frozen_subject_held_out_cohort"
            if canonical_evaluator else "synthetic_contract"
        ),
        "protocol_compliant": canonical_evaluator,
        "analysis_plan_version": str(config["analysis_plan_version"]),
        "split_version": str(splits["split_version"]),
        "protocol_integrity": protocol_integrity,
        "design": str(config["evaluation"]["design"]),
        "primary_metric": primary_metric,
        "parameter_grid": [dict(parameters) for parameters in grid],
        "discovery": {
            "expected_trial_count": len(all_subjects) * len(speeds),
            "paired_trial_count": len(trials),
            "failed_trial_count": len(discovery_failures),
            "failure_counts": _failure_counts(list(discovery_failures.values())),
        },
        "folds": public_folds,
        "summary": summary,
        "privacy": {
            "absolute_paths_included": False,
            "raw_or_sample_level_data_included": False,
            "participant_or_trial_level_metrics_included": False,
            "participant_identifiers_included": False,
        },
        "input_integrity": input_integrity,
        "claims_boundary": list(config.get("claims_boundary", [])),
    }


def render_cohort_json(payload: Mapping[str, object]) -> str:
    """Canonical, byte-stable representation used by the CLI and tests."""

    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


__all__ = [
    "CohortTrial",
    "discover_cohort",
    "render_cohort_json",
    "run_cohort",
]
