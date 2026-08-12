"""Create tiny PhysioNet-shaped gait datasets without including subject data.

The generated signals are analytical and deterministic.  They deliberately
exercise different source rates: Xsens-style joint kinematics at 60 Hz and
bilateral force plates at 1 kHz by default.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class FixturePaths:
    root: str
    imu_dir: str
    joint_angles: str
    force_plate: str
    subject: str
    speed: str
    stride_hz: float
    fp_offset_s: float


def _timestamp(index: int, rate_hz: float, mode: str) -> Optional[float]:
    if mode == "missing":
        return None
    value = index / rate_hz
    if mode == "nonmonotonic" and index == 3:
        return 0.0
    if mode == "wrong_rate":
        return 2.0 * value
    if mode != "valid" and mode != "nonmonotonic":
        raise ValueError(
            "timestamp mode must be valid, missing, nonmonotonic, or wrong_rate"
        )
    return value


def _vertical_force(t: float, strike_times, peak_n: float = 750.0) -> float:
    """Smooth 350 ms stance pulse beginning at each heel strike."""
    for strike in strike_times:
        u = (t - strike) / 0.35
        if 0.0 <= u <= 1.0:
            return peak_n * math.sin(math.pi * u)
    return 0.0


def create_trial(
    root: str,
    *,
    subject: str = "S1",
    speed: str = "0.75",
    duration_s: float = 20.0,
    stride_hz: float = 1.0,
    kinematics_rate_hz: float = 60.0,
    force_rate_hz: float = 1000.0,
    fp_offset_s: float = 0.0,
    joint_timestamp_mode: str = "valid",
    force_timestamp_mode: str = "valid",
    missing_force: bool = False,
    malformed_joint: bool = False,
    invalid_joint_numeric: bool = False,
    uppercase_headers: bool = False,
    ambiguous_joint: bool = False,
    invalid_force_numeric: bool = False,
    ambiguous_force: bool = False,
    force_polarity: float = 1.0,
    kinematics_gap_s: float = 0.0,
    frame_mode: str = "valid",
) -> FixturePaths:
    """Write one dataset-style subject/speed trial and return its paths."""
    dataset = os.path.join(root, "Dataset")
    imu_dir = os.path.join(dataset, "IMU_Data", f"IMU_{subject}_{speed}")
    force_dir = os.path.join(dataset, "FP_Data")
    os.makedirs(imu_dir, exist_ok=True)
    os.makedirs(force_dir, exist_ok=True)

    joint_path = os.path.join(imu_dir, "Joint Angles ZXY.csv")
    force_path = os.path.join(force_dir, f"FP_{subject}_{speed}.csv")

    # These are the exact semantic joint headers in the released Xsens export.
    joint_headers = [
        "Frame",
        "Left Knee Flexion/Extension",
        "Right Knee Flexion/Extension",
    ]
    if joint_timestamp_mode != "missing":
        joint_headers.insert(1, "Time")
    if malformed_joint:
        joint_headers = ["Frame", "Time", "Left Hip Z"]
    elif uppercase_headers:
        joint_headers = [header.upper() for header in joint_headers]
    if ambiguous_joint and not malformed_joint:
        joint_headers.append("Left-Knee-Flexion Extension")

    with open(joint_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(joint_headers)
        count = int(round(duration_s * kinematics_rate_hz))
        if frame_mode not in {"valid", "duplicate", "backward", "fractional"}:
            raise ValueError(
                "frame_mode must be valid, duplicate, backward, or fractional"
            )
        for index in range(count):
            t = index / kinematics_rate_hz
            stamp = _timestamp(index, kinematics_rate_hz, joint_timestamp_mode)
            if stamp is not None and kinematics_gap_s and index >= count // 2:
                stamp += kinematics_gap_s
            frame = index
            if kinematics_gap_s and index >= count // 2:
                frame += int(round(kinematics_gap_s * kinematics_rate_hz))
            if frame_mode == "duplicate" and index == 3:
                frame = 2
            elif frame_mode == "backward" and index == 3:
                frame = 1
            elif frame_mode == "fractional" and index == 3:
                frame = 3.5
            knee_left = 20.0 + 30.0 * math.sin(2.0 * math.pi * stride_hz * t)
            knee_right = 20.0 + 30.0 * math.sin(2.0 * math.pi * stride_hz * t + math.pi)
            if malformed_joint:
                row = [frame, stamp if stamp is not None else "", 10.0]
            else:
                row = [frame]
                if stamp is not None:
                    row.append(f"{stamp:.9f}")
                left_value = (
                    "not-a-number"
                    if invalid_joint_numeric and index == 3
                    else f"{knee_left:.9f}"
                )
                row.extend((left_value, f"{knee_right:.9f}"))
                if ambiguous_joint:
                    row.append(f"{knee_left:.9f}")
            writer.writerow(row)

    if not missing_force:
        left_strikes = []
        right_strikes = []
        stride_period = 1.0 / stride_hz
        strike = 1.0
        while strike < duration_s - 0.2:
            left_strikes.append(strike + fp_offset_s)
            right_strikes.append(strike + 0.5 * stride_period + fp_offset_s)
            strike += stride_period

        # The actual Bertec export has 22 named columns (11 per plate), not the
        # abbreviated layout described by one upstream README. Populate every
        # column so tests catch positional parsing while keeping non-Fz signals
        # analytically uninteresting.
        channels = (
            "Timestamp", "Sync", "Aux", "Fx", "Fy", "Fz",
            "Mx", "My", "Mz", "COPx", "COPy",
        )
        force_headers = [
            f"{plate}:{channel}" for plate in (1, 2) for channel in channels
        ]
        if ambiguous_force:
            force_headers.append("1_Fz")
        with open(force_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(force_headers)
            count = int(round(duration_s * force_rate_hz))
            for index in range(count):
                t = index / force_rate_hz
                stamp = _timestamp(index, force_rate_hz, force_timestamp_mode)
                timestamp = "" if stamp is None else f"{stamp:.9f}"
                left_fz = f"{force_polarity * _vertical_force(t, left_strikes):.6f}"
                right_fz = f"{force_polarity * _vertical_force(t, right_strikes):.6f}"
                if invalid_force_numeric and index == 3:
                    left_fz = "not-a-number"
                row = [
                    timestamp, "0", "0", "0", "0", left_fz,
                    "0", "0", "0", "0", "0",
                    timestamp, "0", "0", "0", "0", right_fz,
                    "0", "0", "0", "0", "0",
                ]
                if ambiguous_force:
                    row.append(left_fz)
                writer.writerow(row)

    return FixturePaths(
        root=dataset,
        imu_dir=imu_dir,
        joint_angles=joint_path,
        force_plate=force_path,
        subject=subject,
        speed=speed,
        stride_hz=stride_hz,
        fp_offset_s=fp_offset_s,
    )
