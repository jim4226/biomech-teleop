"""Command-line interface for the frozen PhysioNet gait cohort run."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

from biomech_teleop.evaluation.physionet_cohort import render_cohort_json, run_cohort


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="biomech-physionet-cohort",
        description=(
            "Run the frozen five-fold subject-held-out gait analysis plan "
            "against an already-downloaded PhysioNet Dataset directory."
        ),
    )
    parser.add_argument(
        "dataset_root",
        help="Directory containing Dataset, or the Dataset directory itself.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help=(
            "Pinned analysis-plan config from a source checkout. Its sibling "
            "split and dataset manifests are resolved from this file."
        ),
    )
    parser.add_argument(
        "--splits",
        default=None,
        help="Frozen split JSON; defaults to the file named by --config.",
    )
    parser.add_argument(
        "--checksums",
        default=None,
        help=(
            "Official SHA256SUMS.txt; otherwise auto-discovered beside Dataset. "
            "Required for a protocol-compliant run."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write canonical JSON here instead of stdout.",
    )
    return parser


def _write(rendered: str, output: str = None) -> None:
    if output:
        directory = os.path.dirname(os.path.abspath(output))
        descriptor, temporary = tempfile.mkstemp(
            prefix=".physionet-cohort-", suffix=".tmp", dir=directory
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


def _canonical_path(path: str) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        with open(args.config, "r", encoding="utf-8") as handle:
            configured = json.load(handle)
        config_directory = os.path.dirname(os.path.abspath(args.config))
        configured_dataset = configured.get("dataset", {})
        resolved_splits = args.splits or os.path.join(
            config_directory,
            str(configured_dataset.get("splits", "splits_v1.json")),
        )
        resolved_manifest = os.path.join(
            config_directory,
            str(configured_dataset.get("manifest", "manifest_v1.json")),
        )
    except (OSError, ValueError, json.JSONDecodeError, AttributeError):
        sys.stderr.write("cohort setup failed: invalid configuration\n")
        return 2

    if args.output:
        protected = [
            args.config, resolved_splits, resolved_manifest, args.checksums,
        ]
        root = os.path.abspath(args.dataset_root)
        nested = os.path.join(root, "Dataset")
        data_root = (
            nested
            if os.path.isdir(os.path.join(nested, "IMU_Data"))
            or os.path.isdir(os.path.join(nested, "FP_Data"))
            else root
        )
        protected.extend(
            candidate for candidate in (
                os.path.join(root, "SHA256SUMS.txt"),
                os.path.join(data_root, "SHA256SUMS.txt"),
                os.path.join(os.path.dirname(data_root), "SHA256SUMS.txt"),
            )
            if os.path.isfile(candidate)
        )
        output_path = _canonical_path(args.output)
        if any(
            item and output_path == _canonical_path(item)
            for item in protected
        ):
            sys.stderr.write("cohort setup failed: unsafe output path\n")
            return 2
        data_root = _canonical_path(data_root)
        try:
            if os.path.commonpath([data_root, output_path]) == data_root:
                sys.stderr.write("cohort setup failed: output must be outside Dataset\n")
                return 2
        except ValueError:
            pass
    try:
        payload = run_cohort(
            args.dataset_root,
            config_path=args.config,
            splits_path=args.splits,
            checksum_manifest_path=args.checksums,
        )
        _write(render_cohort_json(payload), args.output)
        return 0 if payload.get("status") == "ok" else 2
    except (OSError, ValueError, json.JSONDecodeError) as failure:
        # Protocol/configuration failures happen before a cohort artifact can
        # truthfully be constructed. Keep stderr concise and path-free.
        sys.stderr.write("cohort setup failed: {}\n".format(type(failure).__name__))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
