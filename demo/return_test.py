"""Paired synthetic camera-return stress test. See docs/camera-return.md."""

import argparse
import csv
import math
from statistics import mean
from typing import NamedTuple

import synthetic  # Sets up the package path for standalone demos.
from biomech_teleop.camera_return import CameraReturnFilter
from biomech_teleop.pose_imu_fusion import InnovationResetFilter
from knee_replay import replay

GAP = (20.0, 22.0)
METHODS = ("blend", "fixed", "monitor", "guard")
WINDOWS = ((22.0, 25.0), (25.0, 30.0))
# Rate reversal time, camera shift duration in seconds.
CASES = {
    "stable": (math.inf, 0.0),
    "shift_short": (math.inf, 0.65),
    "shift": (math.inf, 1.0),
    "at_onset": (20.0, 0.0),
    "midway": (21.0, 0.0),
    "both": (20.0, 1.0),
    "opposed": (21.0, 0.65),
    "persistent": (math.inf, math.inf),
}


class Result(NamedTuple):
    condition: str
    seed: int
    stride_hz: float
    sign: int
    early: tuple
    late: tuple
    monitor_resets: int
    guard_resets: int


def estimates(times, rates, pose_times, poses):
    """Consume only observations. Yield the four estimates and two restart flags."""
    guard = monitor = None
    for i, row in enumerate(replay(times, rates, pose_times, poses)):
        flags = False, False
        if guard is not None:
            dt = times[i] - times[i - 1]
            rate = 0.5 * (rates[i] + rates[i - 1])
            guard.predict(rate, dt)
            monitor.predict(rate, dt)
            if row.pose is not None:
                flags = monitor.update_angle(row.pose), guard.update_angle(row.pose)
        elif row.pose is not None:
            guard = CameraReturnFilter(row.pose)
            monitor = InnovationResetFilter(row.pose)
        if guard is None:
            yield None, flags
        else:
            yield (row.complementary, row.corrected, monitor.angle, guard.angle), flags


def inject(data, case, sign):
    """Create paired faults without changing the source or its reference."""
    switch, duration = CASES[case]
    if sign not in (-1, 1):
        raise ValueError("Sign must be -1 or 1")
    times, poses = data["t"], data["pose_t"]
    if len(times) != len(data["knee_rate_imu"]) or len(poses) != len(data["pose_knee"]):
        raise ValueError("Mismatched timestamps and observations")
    rates = [u + sign * (0.02 if t < switch else -0.02)
             for t, u in zip(times, data["knee_rate_imu"])]
    angles = []
    for t, p in zip(poses, data["pose_knee"]):
        if GAP[0] <= t < GAP[1]:
            p = None
        elif p is not None and GAP[1] <= t < GAP[1] + duration:
            p += sign * math.radians(-4.5 if case == "opposed" else 6.0)
        angles.append(p)
    return times, rates, poses, angles


def run(data, seed, case, sign):
    if len(data["knee_true"]) != len(data["t"]):
        raise ValueError("Mismatched reference and IMU grid")
    errors = [[0.0] * len(METHODS) for _ in WINDOWS]
    counts = [0] * len(WINDOWS)
    resets = [0, 0]
    for i, (angles, flags) in enumerate(estimates(*inject(data, case, sign))):
        t = data["t"][i]
        if not GAP[1] <= t < WINDOWS[-1][1]:
            continue
        if angles is None or not math.isfinite(data["knee_true"][i]):
            raise ValueError("Missing estimate or reference within scoring window")
        w = int(t >= WINDOWS[1][0])
        counts[w] += 1
        for j, angle in enumerate(angles):
            errors[w][j] += (angle - data["knee_true"][i]) ** 2
        for j, flag in enumerate(flags):
            resets[j] += int(flag)
    if not all(counts):
        raise ValueError("No samples for one or more windows")
    scores = [tuple(math.degrees(math.sqrt(e / n)) for e in row)
              for row, n in zip(errors, counts)]
    return Result(case, seed, data["stride_hz"], sign, *scores, *resets)


def trials():
    for seed in range(9201, 9225):
        speed = 0.91 if seed <= 9212 else 1.11
        data = synthetic.generate(duration=30, stride_hz=speed, seed=seed)
        for sign in (-1, 1):
            for case in CASES:
                yield run(data, seed, case, sign)


def save_scores(stream, results):
    writer = csv.writer(stream, lineterminator="\n")
    labels = [w + "_" + m + "_deg" for w in ("early", "late") for m in METHODS]
    writer.writerow([*Result._fields[:4], *labels, *Result._fields[-2:]])
    for row in results:
        scores = [f"{s:.6f}" for s in row.early + row.late]
        writer.writerow([*row[:4], *scores, *row[-2:]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", metavar="NEW_FILE", help="Write each paired run, without overwriting")
    args = parser.parse_args()
    results = list(trials())
    if args.csv:
        with open(args.csv, "x", newline="", encoding="utf-8") as stream:
            save_scores(stream, results)
    print("Synthetic only. Mean per-run RMSE in degrees, then runs with a restart.")
    print("Case            n      0-3s after return         3-8s after return       resets")
    print("                   blend  fixed monitor  guard  blend  fixed monitor  guard  mon guard")
    for case in CASES:
        rows = [r for r in results if r.condition == case]
        means = [mean(column) for column in zip(*(r.early + r.late for r in rows))]
        scores = " ".join(f"{m:6.3f}" for m in means)
        mon = sum(bool(r.monitor_resets) for r in rows)
        guard = sum(bool(r.guard_resets) for r in rows)
        print(f"{case:14} {len(rows):2} {scores} {mon:4} {guard:4}")


if __name__ == "__main__":
    main()
