"""Strict readers for the PhysioNet multimodal gait benchmark.

Raw participant files are inputs, never package data.  Column selection is
semantic and fails closed if more than one column could satisfy a required
signal.  Xsens frame numbers are retained so a dropped or repeated frame cannot
be hidden by reconstructing time from the CSV row number.
"""

from __future__ import annotations

import csv
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple, Union

PathLike = Union[str, os.PathLike]


class QCFailure(Exception):
    """Structured, user-actionable benchmark failure."""

    def __init__(self, code: str, message: str, details: Mapping[str, object] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = dict(details or {})

    def to_dict(self) -> Dict[str, object]:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass(frozen=True)
class KinematicsSeries:
    time_s: Tuple[float, ...]
    knee_flexion_deg: Tuple[float, ...]
    source_path: str
    time_source: str


@dataclass(frozen=True)
class ForcePlateSeries:
    time_s: Tuple[float, ...]
    left_fz_n: Tuple[float, ...]
    right_fz_n: Tuple[float, ...]
    source_path: str
    time_source: str


def _normalise(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _read_rows(path: PathLike) -> Tuple[str, List[str], List[List[str]]]:
    source = str(Path(path))
    if not Path(path).is_file():
        raise QCFailure("file_not_found", "Input CSV does not exist.", {"path": source})
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            rows = list(reader)
    except OSError as exc:
        raise QCFailure("file_not_found", "Input CSV could not be opened.", {"path": source, "error": str(exc)})
    rows = [row for row in rows if row and any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise QCFailure("empty_file", "CSV has no data rows.", {"path": source})
    headers = [cell.strip() for cell in rows[0]]
    if len(set(_normalise(h) for h in headers)) != len(headers):
        duplicates = sorted(h for h in headers if sum(_normalise(x) == _normalise(h) for x in headers) > 1)
        raise QCFailure("ambiguous_header", "CSV contains duplicate normalized headers.", {"path": source, "headers": duplicates})
    width = len(headers)
    for line, row in enumerate(rows[1:], 2):
        if len(row) != width:
            raise QCFailure("invalid_numeric", "CSV row has the wrong number of columns.", {"path": source, "line": line, "expected": width, "actual": len(row)})
    return source, headers, rows[1:]


def _select(headers: Sequence[str], predicate, label: str, source: str, required: bool = True) -> int:
    matches = [i for i, header in enumerate(headers) if predicate(_normalise(header))]
    if len(matches) > 1:
        raise QCFailure("ambiguous_header", f"More than one column matches {label}.", {"path": source, "headers": [headers[i] for i in matches]})
    if not matches:
        if required:
            raise QCFailure("missing_required_header", f"No column matches {label}.", {"path": source, "headers": list(headers)})
        return -1
    return matches[0]


def _time_predicate(name: str) -> bool:
    return name in {"time", "times", "timesec", "times", "timestamp", "elapsedtime", "sampletime"} or name.endswith("timestamp")


def _float_column(rows: Sequence[Sequence[str]], index: int, header: str, source: str) -> List[float]:
    values: List[float] = []
    for line, row in enumerate(rows, 2):
        try:
            value = float(row[index].strip())
        except (ValueError, TypeError):
            raise QCFailure("invalid_numeric", "Required signal contains a non-numeric value.", {"path": source, "line": line, "header": header, "value": row[index]})
        if not math.isfinite(value):
            raise QCFailure("invalid_numeric", "Required signal contains a non-finite value.", {"path": source, "line": line, "header": header, "value": row[index]})
        values.append(value)
    return values


def _strictly_increasing(values: Sequence[float]) -> bool:
    return len(values) > 1 and all(b > a for a, b in zip(values, values[1:]))


def _frame_time_axis(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    source: str,
    sample_rate_hz: float,
) -> Tuple[List[float], str]:
    """Use the Xsens ``Frame`` column as the authoritative sample clock.

    The released joint-angle files contain no timestamp column.  Preserving
    frame-number gaps makes the evaluator's maximum-gap QC meaningful.  CSVs
    without a frame column may still use the generic timestamp/rate policy.
    """
    frame_matches = [
        index for index, header in enumerate(headers)
        if _normalise(header) in {"frame", "framenumber"}
    ]
    if len(frame_matches) > 1:
        raise QCFailure(
            "ambiguous_header",
            "More than one column matches the Xsens frame number.",
            {"path": source, "headers": [headers[index] for index in frame_matches]},
        )
    if not frame_matches:
        return _time_axis(headers, rows, source, sample_rate_hz)
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise QCFailure(
            "invalid_configuration",
            "Sample rate must be positive.",
            {"sample_rate_hz": sample_rate_hz},
        )
    index = frame_matches[0]
    frames = _float_column(rows, index, headers[index], source)
    if any(not value.is_integer() for value in frames):
        raise QCFailure(
            "invalid_frame_sequence",
            "Xsens frame numbers must be integers.",
            {"path": source, "header": headers[index]},
        )
    if not _strictly_increasing(frames):
        raise QCFailure(
            "invalid_frame_sequence",
            "Xsens frame numbers must be strictly increasing.",
            {"path": source, "header": headers[index]},
        )
    origin = frames[0]
    return [(frame - origin) / sample_rate_hz for frame in frames], "frame"


def _time_axis(headers: Sequence[str], rows: Sequence[Sequence[str]], source: str, sample_rate_hz: float) -> Tuple[List[float], str]:
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise QCFailure("invalid_configuration", "Sample rate must be positive.", {"sample_rate_hz": sample_rate_hz})
    candidates = [i for i, header in enumerate(headers) if _time_predicate(_normalise(header))]
    # Prefer a single unprefixed semantic time column over per-plate clocks.
    preferred = [i for i in candidates if _normalise(headers[i]) in {"time", "times", "timesec", "timestamp", "elapsedtime", "sampletime"}]
    if len(preferred) == 1:
        candidates = preferred
    usable: List[List[float]] = []
    for index in candidates:
        try:
            values = _float_column(rows, index, headers[index], source)
        except QCFailure:
            continue
        if _strictly_increasing(values):
            usable.append(values)
    # Two force plates may expose duplicate clocks.  Accept them only when
    # equivalent; otherwise reconstruct the documented uniform time base.
    if usable and all(
        len(values) == len(usable[0])
        and all(abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b)) for a, b in zip(values, usable[0]))
        for values in usable[1:]
    ):
        deltas = sorted(b - a for a, b in zip(usable[0], usable[0][1:]))
        observed_dt = deltas[len(deltas) // 2]
        expected_dt = 1.0 / sample_rate_hz
        if abs(observed_dt - expected_dt) <= 0.10 * expected_dt:
            origin = usable[0][0]
            return [value - origin for value in usable[0]], "column"
    return [i / sample_rate_hz for i in range(len(rows))], "sample_rate"


def _knee_predicate(side: str):
    exact = side + "kneeflexionextension"

    def predicate(name: str) -> bool:
        return name == exact

    return predicate


def _fz_predicate(side: str):
    plate = "2" if side == "right" else "1"
    word = side

    def predicate(name: str) -> bool:
        # The official export uses exact 1:Fz (left) and 2:Fz (right) names.
        # Do not let prefix matching turn 10:Fz or 21:Fz into valid channels.
        return name == plate + "fz" or name in {
            word + "fz",
            word + "verticalforce",
            word + "verticalgrf",
        }

    return predicate


def read_joint_angles_csv(path: PathLike, *, sample_rate_hz: float = 60.0, side: str = "right") -> KinematicsSeries:
    side = side.casefold()
    if side not in {"left", "right"}:
        raise QCFailure("invalid_configuration", "Side must be 'left' or 'right'.", {"side": side})
    source, headers, rows = _read_rows(path)
    index = _select(
        headers,
        _knee_predicate(side),
        f"exact Xsens {side} Knee Flexion/Extension",
        source,
    )
    values = _float_column(rows, index, headers[index], source)
    times, time_source = _frame_time_axis(headers, rows, source, sample_rate_hz)
    if len(values) < 2:
        raise QCFailure("insufficient_samples", "Kinematics CSV needs at least two samples.", {"path": source})
    return KinematicsSeries(tuple(times), tuple(values), source, time_source)


def read_force_plate_csv(path: PathLike, *, sample_rate_hz: float = 1000.0) -> ForcePlateSeries:
    source, headers, rows = _read_rows(path)
    left_index = _select(headers, _fz_predicate("left"), "left vertical ground reaction force", source)
    right_index = _select(headers, _fz_predicate("right"), "right vertical ground reaction force", source)
    left = _float_column(rows, left_index, headers[left_index], source)
    right = _float_column(rows, right_index, headers[right_index], source)
    times, time_source = _time_axis(headers, rows, source, sample_rate_hz)
    if len(times) < 2:
        raise QCFailure("insufficient_samples", "Force-plate CSV needs at least two samples.", {"path": source})
    return ForcePlateSeries(tuple(times), tuple(left), tuple(right), source, time_source)
