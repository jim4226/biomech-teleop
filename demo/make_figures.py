"""Render the demo figures (requires matplotlib; the core library does not).

    python3 demo/make_figures.py

Writes PNGs to demo/figures/. Three plots show the deterministic synthetic
walk. The others show the reference curves and the benchmark results.
"""

from __future__ import annotations

import csv
import math
from statistics import mean
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from biomech_teleop import linalg as la               # noqa: E402
from biomech_teleop import normative_gait as ng       # noqa: E402
from biomech_teleop.imu_ekf import ImuEkf             # noqa: E402
from biomech_teleop.gait import GaitPhaseEstimator    # noqa: E402
from knee_replay import replay  # noqa: E402

import synthetic  # noqa: E402

FIG = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG, exist_ok=True)
INK = "#0f1e2e"
CY = "#0e8ea6"
AMBER = "#c8791b"
GREY = "#9aa4ad"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.titlesize": 11, "figure.dpi": 130})


def _capture(duration=45.0):
    data = synthetic.generate(duration=duration)
    dt = data["imu_dt"]
    ekf = ImuEkf(gyro_noise=0.02, gyro_bias_noise=1e-4, accel_noise=0.4)
    ekf.init_from_accel(data["accel"][0])
    gait = GaitPhaseEstimator(freq_hz0=0.8)
    estimates = replay(data["t"], data["knee_rate_imu"], data["pose_t"], data["pose_knee"])
    cap = {"t": [], "pitch_true": [], "pitch_est": [], "bias_est": [],
           "freq": [], "phase": [], "knee_true": [], "knee_fused": [],
           "pose_t": [], "pose_knee": []}
    for i, row in enumerate(estimates):
        t = data["t"][i]
        ekf.predict(data["gyro"][i], dt)
        ekf.update_accel(data["accel"][i])
        if row.fused is None:
            continue
        if row.pose is not None:
            cap["pose_t"].append(t)
            cap["pose_knee"].append(math.degrees(row.pose))
        gait.update(row.fused, dt)
        cap["t"].append(t)
        cap["pitch_true"].append(math.degrees(data["thigh_pitch_true"][i]))
        cap["pitch_est"].append(math.degrees(ekf.euler_rpy()[1]))
        cap["bias_est"].append(tuple(ekf.bias))
        cap["freq"].append(gait.frequency_hz)
        cap["phase"].append(gait.phase)
        cap["knee_true"].append(math.degrees(data["knee_true"][i]))
        cap["knee_fused"].append(math.degrees(row.fused))
    return data, cap


def fig_ekf(data, cap):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
    m = [t <= 12 for t in cap["t"]]
    t = [cap["t"][i] for i in range(len(m)) if m[i]]
    ax1.plot(t, [cap["pitch_true"][i] for i in range(len(m)) if m[i]], color=INK, lw=2, label="true thigh pitch")
    ax1.plot(t, [cap["pitch_est"][i] for i in range(len(m)) if m[i]], color=CY, lw=1.3, ls="--", label="MEKF estimate")
    ax1.set_ylabel("thigh pitch (deg)")
    ax1.legend(loc="upper right", frameon=False, fontsize=9)
    ax1.set_title("IMU MEKF: orientation tracking & gyro-bias convergence")
    for k, c, lab in [(0, CY, "bias x"), (1, AMBER, "bias y"), (2, GREY, "bias z")]:
        ax2.plot(cap["t"], [b[k] for b in cap["bias_est"]], color=c, lw=1.3, label=f"{lab} est")
        ax2.axhline(data["gyro_bias_true"][k], color=c, lw=0.8, ls=":", alpha=0.7)
    ax2.set_ylabel("gyro bias (rad/s)")
    ax2.set_xlabel("time (s)   -   dotted = true bias")
    ax2.legend(loc="upper right", frameon=False, ncol=3, fontsize=8)
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.text(0.01, 0.01, "SYNTHETIC data (Perry/Winter normative gait + noise, fixed seed)",
             fontsize=7, color=GREY)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(os.path.join(FIG, "ekf_orientation.png")); plt.close(fig)


def fig_gait(data, cap):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True)
    ax1.plot(cap["t"], cap["freq"], color=CY, lw=1.6, label="AFO frequency estimate")
    ax1.axhline(data["stride_hz"], color=INK, lw=1.0, ls=":", label="true stride frequency")
    ax1.set_ylabel("stride freq (Hz)")
    ax1.set_title("Adaptive-frequency oscillator: online gait-phase lock")
    ax1.legend(loc="lower right", frameon=False, fontsize=9)
    m = [30 <= t <= 36 for t in cap["t"]]
    ax2.plot([cap["t"][i] for i in range(len(m)) if m[i]],
             [cap["phase"][i] for i in range(len(m)) if m[i]], color=AMBER, lw=1.4)
    ax2.set_ylabel("gait phase [0,1)")
    ax2.set_xlabel("time (s)")
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.text(0.01, 0.01, "SYNTHETIC data, fixed seed", fontsize=7, color=GREY)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(os.path.join(FIG, "gait_phase.png")); plt.close(fig)


def fig_fusion(data, cap):
    fig, ax = plt.subplots(figsize=(7.2, 4))
    lo, hi = 20.0, 26.0
    m = [lo <= t <= hi for t in cap["t"]]
    ax.plot([cap["t"][i] for i in range(len(m)) if m[i]],
            [cap["knee_true"][i] for i in range(len(m)) if m[i]],
            color=INK, lw=2, label="Ground truth", zorder=3)
    ax.plot([cap["t"][i] for i in range(len(m)) if m[i]],
            [cap["knee_fused"][i] for i in range(len(m)) if m[i]],
            color=CY, lw=1.4, ls="--", label="Pose + IMU", zorder=4)
    pm = [lo <= t <= hi for t in cap["pose_t"]]
    ax.scatter([cap["pose_t"][i] for i in range(len(pm)) if pm[i]],
               [cap["pose_knee"][i] for i in range(len(pm)) if pm[i]],
               s=14, color=AMBER, alpha=0.7, label="Pose samples", zorder=2)
    ax.set_ylabel("Knee flexion (°)")
    ax.set_xlabel("Time (s)")
    fig.suptitle("Estimating knee flexion during a synthetic walk", fontweight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.text(0.5, 0.02, "SYNTHETIC DATA  ·  Normative gait after Perry & Burnfield (2010) and Winter (2009)",
             ha="center", fontsize=8, color=INK)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(os.path.join(FIG, "fusion_knee.png")); plt.close(fig)


def fig_bias():
    """Show all three estimators on the same two-second outage."""
    source = os.path.join(os.path.dirname(__file__), "..", "docs", "knee-scores.csv")
    with open(source, encoding="utf-8", newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["window"] == "during_gap"]
    groups = [("gap", "No offset"), ("gap_plus_bias", "Steady positive"),
              ("negative_bias", "Steady negative"), ("bias_reversal", "Sign reverses")]
    methods = [("complementary_deg", "Simple blend", "#677886"),
               ("kalman_deg", "Original Kalman", "#2e5086"),
               ("bias_filter_deg", "Bias filter", "#007968")]
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
    for i, (key, label, color) in enumerate(methods):
        values = [mean(float(r[key]) for r in rows if r["scenario"] == name)
                  for name, _ in groups]
        heights = [j + 0.235 * (i - 1) for j in range(len(groups))]
        ax.barh(heights, values, height=0.195, color=color, label=label)
        for y, value in zip(heights, values):
            ax.text(value + 0.06, y, f"{value:.2f}°", fontsize=9, color=INK, va="center")
    ax.set_yticks(range(len(groups)), labels=[label for _, label in groups])
    ax.set_xlim(0, 5.4)
    ax.set_ylim(3.52, -0.52)
    ax.set_xticks(range(6), labels=[f"{i}°" for i in range(6)])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dfebee", linewidth=0.7)
    ax.tick_params(axis="both", length=0, pad=8, colors=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.016, 1.005))
    fig.subplots_adjust(left=0.21, right=0.97, top=0.79, bottom=0.18)
    fig.text(0.035, 0.92, "Knee angle error during a two-second camera gap",
             fontsize=15, fontweight="bold", color=INK)
    fig.text(0.035, 0.045, "Mean RMSE across 10 synthetic walks per condition. "
             "The last two rows use fresh noise draws and a faster cadence.", fontsize=9, color=INK)
    fig.savefig(os.path.join(FIG, "rate_bias.png"))
    plt.close(fig)


def fig_recovery():
    """Compare equal one-second windows, with separate panels for the controls."""
    source = os.path.join(os.path.dirname(__file__), "..", "docs", "recovery-scores.csv")
    with open(source, encoding="utf-8", newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["window"].startswith("back_")]
    panels = (("onset", "Rate offset flips at gap onset"),
              ("midway", "Rate offset flips halfway through"),
              ("steady", "Rate offset stays constant"),
              ("pose_error", "Camera is 6° high for one second"))
    methods = (("fixed_deg", "Fixed offset", "#435776", "o", "-", 6),
               ("simple_deg", "Simple blend", "#b45a16", "s", "--", 4),
               ("monitor_deg", "Innovation monitor", "#007968", "D", "-", 3))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7), dpi=160, sharex=True, sharey=True)
    for ax, (condition, title) in zip(axes.flat, panels):
        bins = [[r for r in rows if r["condition"] == condition and r["window"] == f"back_{i:02d}"]
                for i in range(10)]
        ax.axvspan(0, 3, color="#eef3f7", zorder=0)
        for key, label, color, marker, style, size in methods:
            values = [mean(float(r[key]) for r in group) for group in bins]
            ax.plot([i + 0.5 for i in range(10)], values, lw=1.9, color=color, ls=style,
                    marker=marker, markersize=size, markerfacecolor="white" if size == 6 else color,
                    label=label)
        ax.set_title(title, loc="left", pad=9, fontweight="bold")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 5.6)
        ax.set_xticks(range(0, 11, 2))
        ax.set_yticks(range(6), labels=[f"{i}°" for i in range(6)])
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4eb", linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.765, bottom=0.17, hspace=0.37, wspace=0.13)
    fig.text(0.04, 0.935, "Knee angle error after the camera returns", fontsize=16, fontweight="bold")
    axes[0, 0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0.03, 0.84),
                      bbox_transform=fig.transFigure, frameon=False)
    fig.text(0.52, 0.085, "Seconds since the two-second outage ended", ha="center", fontsize=10)
    fig.text(0.04, 0.029, "Each point averages one-second RMSE across 24 synthetic walks. "
             "Shading marks the first three seconds. Lower is better.", fontsize=9)
    fig.savefig(os.path.join(FIG, "recovery.png"))
    plt.close(fig)


def fig_normative():
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    xs = [i / 100.0 for i in range(101)]
    for joint, c in [("hip", CY), ("knee", INK), ("ankle", AMBER)]:
        mean = [ng.sample(joint, p) for p in xs]
        band = [ng.sample_band(joint, p)[1] for p in xs]
        ax.plot([p * 100 for p in xs], mean, color=c, lw=1.8, label=joint)
        ax.fill_between([p * 100 for p in xs],
                        [mean[i] - band[i] for i in range(len(xs))],
                        [mean[i] + band[i] for i in range(len(xs))],
                        color=c, alpha=0.12)
    ax.axvline(ng.GAIT_TOE_OFF * 100, color=GREY, lw=0.8, ls=":")
    ax.text(ng.GAIT_TOE_OFF * 100 + 1.2, ax.get_ylim()[0] + 4, "toe-off", fontsize=8, color=GREY)
    ax.set_xlabel("% gait cycle (heel strike -> heel strike)")
    ax.set_ylabel("flexion / dorsiflexion (deg)")
    ax.set_title("Normative sagittal gait kinematics (mean ± 1 SD)")
    ax.legend(loc="upper center", frameon=False, ncol=3, fontsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.text(0.01, 0.01, ng.CITATION, fontsize=7, color=GREY)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(os.path.join(FIG, "normative_gait.png")); plt.close(fig)


if __name__ == "__main__":
    data, cap = _capture()
    fig_ekf(data, cap)
    fig_gait(data, cap)
    fig_fusion(data, cap)
    fig_normative()
    fig_bias()
    fig_recovery()
    print("wrote figures to", FIG)
    for f in sorted(os.listdir(FIG)):
        print("  ", f)
