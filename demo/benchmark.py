"""Paired synthetic knee benchmarks. Run from the repository with python demo/benchmark.py."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import synthetic  # Sets up the in-tree Python package for standalone demos.
from knee_replay import replay

FIRST = 20260722
SEEDS = range(FIRST, FIRST + 10)
DURATION = 45
WARMUP = 4
GAP = (20, 22)
BIAS = 0.02  # rad/s on the relative knee rate, separate from the thigh gyro
SCENARIOS = ("nominal", "late_pose", "gap", "gap_plus_bias")
FRESH = ("negative_bias", "bias_reversal")
FRESH_SEEDS = range(3001, 3011)
GAPPED = ("gap", "gap_plus_bias") + FRESH


def observations(data, scenario):
    """Change one stream at a time, without generating a different noise draw."""
    if scenario not in SCENARIOS + FRESH:
        raise ValueError("Unknown scenario")
    times = data["t"]
    pose_times = data["pose_t"]
    poses = data["pose_knee"]
    rates = data["knee_rate_imu"]
    if scenario == "late_pose":
        # Uncompensated delay. Deliver the previous value at the next camera
        # tick. No future frame, interpolation or ground truth is available.
        poses = [None] + poses[:-1] if poses else []
    if scenario in GAPPED:
        if len(poses) != len(pose_times):
            raise ValueError("Mismatched camera times and poses")
        poses = [None if GAP[0] <= t < GAP[1] else angle
                 for t, angle in zip(pose_times, poses)]
    if scenario == "gap_plus_bias":
        rates = [rate + BIAS for rate in rates]
    if scenario == "negative_bias":
        rates = [rate - BIAS for rate in rates]
    if scenario == "bias_reversal":
        if len(times) != len(rates):
            raise ValueError("Mismatched IMU times and rates")
        rates = [rate + (BIAS if t < GAP[0] else -BIAS) for rate, t in zip(rates, times)]
    return replay(times, rates, pose_times, poses)


def score(data, scenario):
    """Score all methods on the same rows in each window, in degrees."""
    windows = {"camera": [], "all": []}
    gap = scenario in GAPPED
    if gap:
        windows.update({"during_gap": [], "first_second_back": []})
    if len(data["knee_true"]) != len(data["t"]):
        raise ValueError("Reference length does not match the observation grid")
    for i, row in enumerate(observations(data, scenario)):
        t = data["t"][i]
        if t <= WARMUP:
            continue
        if row.fused is None:
            raise ValueError("No initialization by the end of warmup")
        truth = data["knee_true"][i]
        if not math.isfinite(truth):
            raise ValueError("Nonfinite reference")
        errors = tuple((math.degrees(value - truth)) ** 2
                       for value in (row.held, row.complementary, row.fused, row.corrected))
        windows["all"].append(errors)
        if row.pose is not None:
            windows["camera"].append(errors)
        if gap and GAP[0] <= t < GAP[1]:
            windows["during_gap"].append(errors)
        if gap and GAP[1] <= t < GAP[1] + 1:
            windows["first_second_back"].append(errors)
    result = {}
    for name, rows in windows.items():
        if not rows:
            raise ValueError("No samples in " + name)
        names = ("raw_pose" if name == "camera" else "held_pose",
                 "complementary", "kalman", "bias_filter")
        result[name] = {
            "samples": len(rows),
            "rmse_deg": {key: round(math.sqrt(math.fsum(sq) / len(rows)), 6)
                         for key, sq in zip(names, zip(*rows))},
        }
    return result


def summarize(rows):
    """Count strict per-seed wins using the scores stored to six decimal places."""
    result = {}
    for name in rows[0]["scores"]:
        windows = [row["scores"][name] for row in rows]
        methods = windows[0]["rmse_deg"]
        result[name] = {
            "mean_rmse_deg": {
                method: round(mean(w["rmse_deg"][method] for w in windows), 4)
                for method in methods
            },
            "bias_filter_beats_complementary": sum(
                w["rmse_deg"]["bias_filter"] < w["rmse_deg"]["complementary"] for w in windows
            ),
            "kalman_beats_complementary": sum(
                w["rmse_deg"]["kalman"] < w["rmse_deg"]["complementary"] for w in windows
            ),
        }
    return result


def benchmark(seeds=SEEDS, fresh=FRESH_SEEDS):
    seeds, fresh = list(seeds), list(fresh)
    if not seeds or not fresh or len(set(seeds + fresh)) != len(seeds + fresh):
        raise ValueError("Provide distinct seeds")
    runs = {condition: [] for condition in SCENARIOS + FRESH}
    for group, stride_hz, conditions in ((seeds, 0.95, SCENARIOS), (fresh, 1.10, FRESH)):
        for seed in group:
            data = synthetic.generate(duration=DURATION, stride_hz=stride_hz, seed=seed)
            for name in conditions:
                runs[name].append({"seed": seed, "stride_hz": stride_hz, "scores": score(data, name)})
    return {
        "schema": 1, "source": "synthetic", "seconds": DURATION,
        "excluded_through_s": WARMUP, "imu_hz": 200, "camera_every_imu_ticks": 7,
        "nominal_dropout_probability": 0.05, "gap_start_end_s": list(GAP),
        "added_knee_rate_bias_rad_s": BIAS, "late_pose_delay_s": 7 / 200,
        "complementary_gain": 0.1,
        "results": {name: {"summary": summarize(rows), "runs": rows} for name, rows in runs.items()},
    }


def write_csv(report, file):
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["scenario", "seed", "stride_hz", "window", "samples", "pose_baseline",
                     "pose_deg", "complementary_deg", "kalman_deg", "bias_filter_deg"])
    for name, result in report["results"].items():
        for run in result["runs"]:
            for window, data in run["scores"].items():
                scores = data["rmse_deg"]
                base = "raw_pose" if window == "camera" else "held_pose"
                writer.writerow([name, run["seed"], run["stride_hz"], window,
                                 data["samples"], base, scores[base], scores["complementary"],
                                 scores["kalman"], scores["bias_filter"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Save all scores as JSON to a new file.")
    parser.add_argument("--csv", type=Path, help="Save one CSV row per seed and time window.")
    args = parser.parse_args()
    if ((args.out and args.out.exists()) or (args.csv and args.csv.exists()) or
            (args.out and args.csv and args.out.resolve() == args.csv.resolve())):
        parser.error("Choose a new output file")
    report = benchmark()
    print("Synthetic walks only. Mean of 10 per-seed RMSEs in degrees.")
    print("Negative bias and bias reversal use a fresh set of seeds and a different stride rate.")
    print("Pose = current sample on camera rows, last observed sample otherwise.")
    print(f"{'Scenario':16} {'Window':19} {'Pose':>8} {'Simple':>8} {'Kalman':>8} {'Bias':>8}  Bias < simple")
    for name, result in report["results"].items():
        for window, stats in result["summary"].items():
            pose, simple, kalman, corrected = stats["mean_rmse_deg"].values()
            print(f"{name:16} {window:19} {pose:8.3f} {simple:8.3f} {kalman:8.3f} {corrected:8.3f}  "
                  f"{stats['bias_filter_beats_complementary']:>2}/{len(result['runs'])}")
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as f:
            write_csv(report, f)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
