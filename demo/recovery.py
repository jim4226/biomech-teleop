"""Opt-in synthetic camera recovery experiment. See docs/recovery-protocol.md."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

import synthetic  # Sets up the in-tree Python package for standalone demos.
from benchmark import BIAS, DURATION, GAP, WARMUP
from biomech_teleop.pose_imu_fusion import InnovationResetFilter, RateBiasFilter
from knee_replay import replay

CONDITIONS = ("ordinary", "steady", "onset", "midway", "pose_error")
METHODS = ("simple", "kalman", "fixed", "restart", "monitor")
SEEDS = range(6101, 6125)
BINS = tuple(f"back_{i:02d}" for i in range(10))


class Window(NamedTuple):
    samples: int
    rmse_deg: dict


class Trial(NamedTuple):
    seed: int
    stride_hz: float
    initial_offset: float
    scores: dict
    reset_times: list


def estimates(times, rates, pose_times, poses):
    """Replay only observations. Yield five angles and the monitor's decision."""
    restart = monitor = None
    last_pose_time = None
    for i, row in enumerate(replay(times, rates, pose_times, poses)):
        t = times[i]
        reset = False
        if monitor is not None:
            dt = t - times[i - 1]
            rate = 0.5 * (rates[i - 1] + rates[i])
            restart.predict(rate, dt)
            monitor.predict(rate, dt)
            if row.pose is not None:
                if t - last_pose_time > 0.25:
                    restart = RateBiasFilter(row.pose)
                else:
                    restart.update_angle(row.pose)
                reset = monitor.update_angle(row.pose)
        elif row.pose is not None:
            restart = RateBiasFilter(row.pose)
            monitor = InnovationResetFilter(row.pose)
        if row.pose is not None:
            last_pose_time = t
        if monitor is None:
            yield None, False
        else:
            yield (row.complementary, row.fused, row.corrected, restart.angle, monitor.angle), reset


def observations(data, condition, offset):
    """Inject faults without mutating the source or exposing them to estimators."""
    if condition not in CONDITIONS:
        raise ValueError("Unknown condition")
    times, pose_times = data["t"], data["pose_t"]
    rates, poses = data["knee_rate_imu"], data["pose_knee"]
    if len(times) != len(rates) or len(pose_times) != len(poses):
        raise ValueError("Mismatched timestamps and observations")
    if condition != "ordinary":
        switch = {"onset": GAP[0], "midway": mean(GAP)}.get(condition, math.inf)
        rates = [u + (offset if t < switch else -offset) for t, u in zip(times, rates)]
        poses = [None if GAP[0] <= t < GAP[1] else p for t, p in zip(pose_times, poses)]
        if condition == "pose_error":
            poses = [p + math.radians(6) if p is not None and GAP[1] <= t < GAP[1] + 1 else p
                     for t, p in zip(pose_times, poses)]
    return estimates(times, rates, pose_times, poses)


def score(data, condition, offset):
    """Compute paired per-walk RMSE. Keep reset timestamps, including warmup."""
    if len(data["knee_true"]) != len(data["t"]):
        raise ValueError("Reference length does not match the IMU grid")
    windows = {"all": []}
    if condition != "ordinary":
        windows.update({name: [] for name in ("gap", "first_3s", *BINS, "late")})
    resets = []
    for i, (angles, reset) in enumerate(observations(data, condition, offset)):
        t = data["t"][i]
        if reset:
            resets.append(round(t, 6))
        if t <= WARMUP:
            continue
        truth = data["knee_true"][i]
        if angles is None or not math.isfinite(truth):
            raise ValueError("Need estimates and finite truth after warmup")
        errors = tuple(math.degrees(angle - truth) ** 2 for angle in angles)
        windows["all"].append(errors)
        if condition == "ordinary" or t < GAP[0]:
            continue
        elapsed = t - GAP[1]
        if elapsed < 0:
            windows["gap"].append(errors)
        elif elapsed < len(BINS):
            windows[BINS[int(elapsed)]].append(errors)
            if elapsed < 3:
                windows["first_3s"].append(errors)
        else:
            windows["late"].append(errors)

    scores = {}
    for name, rows in windows.items():
        if not rows:
            raise ValueError("Empty window " + name)
        scores[name] = Window(len(rows), {
            method: round(math.sqrt(math.fsum(column) / len(rows)), 6)
            for method, column in zip(METHODS, zip(*rows))
        })
    return scores, resets


def benchmark():
    runs = {condition: [] for condition in CONDITIONS}
    for seed in SEEDS:
        stride_hz = 0.88 if seed <= 6112 else 1.17
        data = synthetic.generate(duration=DURATION, stride_hz=stride_hz, seed=seed)
        for condition in CONDITIONS:
            offset = 0.0 if condition == "ordinary" else (BIAS if seed % 2 else -BIAS)
            scores, resets = score(data, condition, offset)
            runs[condition].append(Trial(seed, stride_hz, offset, scores, resets))
    return runs


def wins(trials, window, other):
    values = (trial.scores[window].rmse_deg for trial in trials)
    return sum(row["monitor"] < row[other] for row in values)


def decision(runs):
    """Compare sums in integer microdegrees to avoid rounding the means."""
    checks = {}
    for condition, window, tolerance in (
            ("onset", "first_3s", None), ("midway", "first_3s", None),
            ("ordinary", "all", 0.05), ("steady", "all", 0.05), ("steady", "gap", 0.10)):
        trials = runs[condition]
        if len(trials) != len(SEEDS) or {trial.seed for trial in trials} != set(SEEDS):
            raise ValueError("The decision requires all 24 prespecified seeds")
        rows = [trial.scores[window].rmse_deg for trial in trials]
        monitored, fixed = (sum(round(row[m] * 1_000_000) for row in rows)
                            for m in ("monitor", "fixed"))
        if tolerance is None:
            # At least 25% lower mean and 18 strict paired wins.
            passed = 4 * monitored <= 3 * fixed and wins(trials, window, "fixed") >= 18
        else:
            passed = monitored - fixed <= len(trials) * round(tolerance * 1_000_000)
        checks[condition, window] = passed
    return checks


def recovery_time(trial, method):
    """End of first two consecutive sub-degree bins, or None by 10 s."""
    previous = False
    for end, name in enumerate(BINS, 1):
        good = trial.scores[name].rmse_deg[method] < 1
        if previous and good:
            return end
        previous = good
    return None


def write_csv(runs, file):
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["condition", "seed", "stride_hz", "initial_offset_rad_s", "window",
                     "samples", *(m + "_deg" for m in METHODS), "monitor_reset_times_s"])
    for condition, trials in runs.items():
        for trial in trials:
            for name, result in trial.scores.items():
                times = "|".join(map(str, trial.reset_times)) if name == "all" else ""
                writer.writerow([condition, trial.seed, trial.stride_hz, trial.initial_offset,
                                 name, result.samples, *(result.rmse_deg[m] for m in METHODS), times])


def print_summary(runs):
    checks = decision(runs)
    print("Synthetic data only. Mean paired RMSE in degrees across 24 walks.")
    print("Wins count monitor < each of simple, Kalman, fixed, restart, in that order.")
    print("Back_00 starts at 22 s. Recovered = end of first two consecutive bins below 1 deg.")
    for condition, trials in runs.items():
        total = sum(len(r.reset_times) for r in trials)
        print(f"\n{condition} ({total} monitor resets including warmup)")
        print("Window     " + "".join(f"{m:>10}" for m in METHODS) + "   Wins           Check")
        for window in trials[0].scores:
            means = [mean(r.scores[window].rmse_deg[m] for r in trials) for m in METHODS]
            counts = [wins(trials, window, m) for m in METHODS[:-1]]
            passed = checks.get((condition, window))
            result = "" if passed is None else ("PASS" if passed else "FAIL")
            print(f"{window:11}" + "".join(f"{x:10.4f}" for x in means) + "   "
                  + " ".join(f"{n:2}" for n in counts) + f"    {result}")
        if condition != "ordinary":
            delays = [next((t - GAP[1] for t in r.reset_times if GAP[1] <= t < GAP[1] + 10),
                           None) for r in trials]
            for label, values in [("First reset", delays)] + [
                    (m + " recovered", [recovery_time(r, m) for r in trials]) for m in METHODS]:
                hits = [v for v in values if v is not None]
                delay = f"{median(hits):.4f} s" if hits else "n/a"
                print(f"  {label:20} {len(hits):2}/{len(values)} by 10 s, median among hits {delay}")
    print("\nAll frozen criteria passed." if all(checks.values()) else "\nFrozen criteria failed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Save per-seed scores and resets in a new file.")
    args = parser.parse_args()
    if args.csv and args.csv.exists():
        parser.error("Choose a new output file")
    runs = benchmark()
    print_summary(runs)
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as output:
            write_csv(runs, output)


if __name__ == "__main__":
    main()
