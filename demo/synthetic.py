"""Synthetic walking data generator (SYNTHETIC - no human subjects, no hardware).

Produces a self-consistent set of signals for one person walking in place:

* a thigh-segment orientation driven by the normative hip-flexion curve, and the
  gyroscope + accelerometer an IMU on that segment would report;
* a knee-flexion angle driven by the normative knee curve, sampled at a low
  "camera" rate with noise and occasional dropouts (markerless pose), and the
  knee angular rate an IMU pair would report at a high rate.

Everything is generated from the Perry/Winter normative gait curves plus additive
noise with a fixed seed, so the whole demo is deterministic and reproducible. It
is explicitly NOT measured data.
"""

from __future__ import annotations

import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from biomech_teleop import linalg as la          # noqa: E402
from biomech_teleop import normative_gait as ng  # noqa: E402

G = 9.81


def _phase(t: float, stride_hz: float) -> float:
    return (stride_hz * t) % 1.0


def knee_true(t: float, stride_hz: float) -> float:
    """Ground-truth knee flexion (rad) from the normative curve."""
    return math.radians(ng.sample("knee", _phase(t, stride_hz)))


def knee_rate_true(t: float, stride_hz: float, h: float = 1e-4) -> float:
    return (knee_true(t + h, stride_hz) - knee_true(t - h, stride_hz)) / (2 * h)


def thigh_pitch_true(t: float, stride_hz: float) -> float:
    """Thigh sagittal pitch (rad): hip flexion tips the thigh forward."""
    return math.radians(ng.sample("hip", _phase(t, stride_hz)))


def thigh_quat_true(t: float, stride_hz: float) -> la.Quat:
    # sagittal rotation about the medio-lateral (y) axis
    return la.q_from_axis_angle((0.0, 1.0, 0.0), thigh_pitch_true(t, stride_hz))


def generate(
    duration: float = 30.0,
    stride_hz: float = 0.95,
    imu_rate: float = 200.0,
    pose_rate: float = 30.0,
    gyro_noise: float = 0.02,
    gyro_bias=(0.03, -0.02, 0.015),
    accel_noise: float = 0.25,
    pose_noise_deg: float = 3.0,
    knee_rate_noise: float = 0.05,
    dropout_prob: float = 0.05,
    seed: int = 20260722,
):
    """Return a dict of time series for the demo pipeline."""
    rng = random.Random(seed)
    imu_dt = 1.0 / imu_rate
    n = int(duration * imu_rate)
    pose_every = max(1, round(imu_rate / pose_rate))

    out = {
        "imu_dt": imu_dt,
        "stride_hz": stride_hz,
        "cadence_true_spm": stride_hz * 120.0,
        "gyro_bias_true": gyro_bias,
        "t": [], "gyro": [], "accel": [], "q_thigh_true": [],
        "thigh_pitch_true": [],
        "knee_true": [], "knee_rate_true": [],
        "knee_rate_imu": [],
        "pose_t": [], "pose_knee": [],   # low-rate, noisy, may contain None
    }

    for i in range(n):
        t = i * imu_dt
        q = thigh_quat_true(t, stride_hz)

        # gyro: body rate about y (sagittal) = d(thigh pitch)/dt, + bias + noise
        w = (thigh_pitch_true(t + 1e-4, stride_hz) - thigh_pitch_true(t - 1e-4, stride_hz)) / 2e-4
        gyro = (
            gyro_bias[0] + rng.gauss(0, gyro_noise),
            w + gyro_bias[1] + rng.gauss(0, gyro_noise),
            gyro_bias[2] + rng.gauss(0, gyro_noise),
        )
        # accel: gravity rotated into the thigh frame + noise (quasi-static)
        a_body = la.q_rotate(la.q_conj(q), (0.0, 0.0, G))
        accel = tuple(a_body[k] + rng.gauss(0, accel_noise) for k in range(3))

        out["t"].append(t)
        out["gyro"].append(gyro)
        out["accel"].append(accel)
        out["q_thigh_true"].append(q)
        out["thigh_pitch_true"].append(thigh_pitch_true(t, stride_hz))
        out["knee_true"].append(knee_true(t, stride_hz))
        out["knee_rate_true"].append(knee_rate_true(t, stride_hz))
        out["knee_rate_imu"].append(knee_rate_true(t, stride_hz) + rng.gauss(0, knee_rate_noise))

        if i % pose_every == 0:
            out["pose_t"].append(t)
            if rng.random() < dropout_prob:
                out["pose_knee"].append(None)  # missed detection
            else:
                out["pose_knee"].append(knee_true(t, stride_hz)
                                        + math.radians(rng.gauss(0, pose_noise_deg)))
    return out
