"""CLI for the PhysioNet Xsens-knee gait-phase benchmark."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import PurePosixPath, PureWindowsPath

from biomech_teleop.datasets.physionet_gait import QCFailure
from biomech_teleop.evaluation.physionet_gait import evaluate_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joint_angles_csv")
    parser.add_argument("force_plate_csv")
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--output", help="Write JSON to this path instead of stdout.")
    parser.add_argument("--sample-rate-kinematics", type=float, default=60.0)
    parser.add_argument("--sample-rate-force", type=float, default=1000.0)
    parser.add_argument("--calibration-start-s", type=float, default=0.0)
    parser.add_argument("--calibration-s", type=float, default=10.0)
    parser.add_argument("--score-start-s", type=float, default=10.0)
    parser.add_argument("--score-end-s", type=float, default=50.0)
    parser.add_argument("--threshold-n", type=float)
    parser.add_argument("--hysteresis-n", type=float)
    parser.add_argument("--high-threshold-fraction", type=float, default=0.10)
    parser.add_argument("--release-threshold-fraction", type=float, default=0.05)
    parser.add_argument("--refractory-s", type=float, default=0.5)
    parser.add_argument("--min-contact-s", type=float, default=0.20)
    parser.add_argument("--min-swing-s", type=float, default=0.20)
    parser.add_argument("--lowpass-hz", type=float, default=20.0)
    parser.add_argument("--freq-hz0", type=float, default=0.9)
    parser.add_argument("--dc-tau", type=float, default=1.0)
    parser.add_argument("--max-kinematics-gap-s", type=float, default=0.25)
    parser.add_argument("--minimum-calibration-resultant-length", type=float, default=0.5)
    return parser


def _write(payload, output=None) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if output:
        directory = os.path.dirname(os.path.abspath(output))
        descriptor, temporary = tempfile.mkstemp(
            prefix=".physionet-gait-", suffix=".tmp", dir=directory
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(rendered)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, output)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
    else:
        sys.stdout.write(rendered)


def _safe_details(value, key=""):
    if isinstance(value, dict):
        return {
            str(item_key): _safe_details(item, str(item_key))
            for item_key, item in value.items()
            if "path" not in str(item_key).casefold()
            and "file" not in str(item_key).casefold()
            and "error" not in str(item_key).casefold()
            and "exception" not in str(item_key).casefold()
        }
    if isinstance(value, (list, tuple)):
        return [_safe_details(item, key) for item in value]
    if isinstance(value, str):
        if (
            os.path.isabs(value)
            or PureWindowsPath(value).is_absolute()
            or PurePosixPath(value).is_absolute()
            or ":\\" in value
        ):
            return "local_path_redacted"
    return value


def _canonical_path(path):
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    options = vars(args).copy()
    joint_angles = options.pop("joint_angles_csv")
    force_plate = options.pop("force_plate_csv")
    output = options.pop("output")
    if output and _canonical_path(output) in {
        _canonical_path(joint_angles), _canonical_path(force_plate)
    }:
        _write(
            {
                "status": "failed",
                "failure": {
                    "code": "unsafe_output_path",
                    "message": "Output must not replace an input recording.",
                    "details": {},
                },
            }
        )
        return 2
    try:
        result = evaluate_paths(joint_angles, force_plate, **options)
        _write(result.to_dict(), output)
        return 0
    except QCFailure as failure:
        # Reader diagnostics may contain machine-local paths. Public CLI output
        # reports the structured reason without serializing those paths.
        details = _safe_details(failure.details)
        _write(
            {
                "status": "failed",
                "failure": {
                    "code": failure.code,
                    "message": failure.message,
                    "details": details,
                },
            },
            output,
        )
        return 2
    except OSError:
        sys.stderr.write("benchmark setup or output failed: OSError\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
