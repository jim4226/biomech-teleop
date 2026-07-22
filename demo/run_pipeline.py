"""End-to-end offline pipeline over synthetic walking data (standard library only).

Runs the whole stack and prints error metrics against the known ground truth:

  IMU MEKF        -> thigh orientation           (tilt RMSE vs truth)
  gait oscillator -> cycle phase + cadence       (cadence error vs truth)
  pose+IMU fusion -> knee angle                  (fused RMSE vs pose-only RMSE)

Run:  python3 demo/run_pipeline.py
It also writes the fused time series to demo/data/pipeline_output.csv.
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from biomech_teleop import linalg as la              # noqa: E402
from biomech_teleop.imu_ekf import ImuEkf            # noqa: E402
from biomech_teleop.gait import GaitPhaseEstimator   # noqa: E402
from biomech_teleop.pose_imu_fusion import JointKalman  # noqa: E402

import synthetic  # noqa: E402


def run(duration: float = 45.0, verbose: bool = True):
    data = synthetic.generate(duration=duration)
    dt = data["imu_dt"]

    ekf = ImuEkf(gyro_noise=0.02, gyro_bias_noise=1e-4, accel_noise=0.4)
    ekf.init_from_accel(data["accel"][0])

    gait = GaitPhaseEstimator(freq_hz0=0.8)
    knee_kf = JointKalman(accel_noise=80.0, init_angle=data["knee_true"][0])

    pose_idx = 0
    pose_t = data["pose_t"]
    pose_knee = data["pose_knee"]

    tilt_sq = 0.0
    n_tilt = 0
    fused_sq = 0.0
    n_fused = 0
    pose_sq = 0.0
    n_pose = 0
    warmup = 4.0  # seconds; excluded from error metrics (filter lock-in)

    rows = []
    for i, t in enumerate(data["t"]):
        # --- IMU orientation EKF -----------------------------------------
        ekf.predict(data["gyro"][i], dt)
        ekf.update_accel(data["accel"][i])

        # --- pose + IMU knee fusion --------------------------------------
        knee_kf.predict(dt)
        knee_kf.update_rate(data["knee_rate_imu"][i], noise=0.05)
        pose_now = None
        if pose_idx < len(pose_t) and abs(pose_t[pose_idx] - t) < 0.5 * dt:
            pose_now = pose_knee[pose_idx]
            if pose_now is not None:
                knee_kf.update_angle(pose_now, noise=math.radians(3.0))
                if t > warmup:
                    pose_sq += (pose_now - data["knee_true"][i]) ** 2
                    n_pose += 1
            pose_idx += 1

        # --- gait phase from the filtered knee signal --------------------
        # the fused angle is smooth and drift-free, which is what the
        # frequency-locking oscillator wants as its drive.
        gait.update(knee_kf.angle, dt)

        # --- metrics (after warm-up) -------------------------------------
        if t > warmup:
            # tilt error: geodesic angle between the gravity direction the EKF
            # believes and the true one (yaw is unobservable, so compare tilt).
            g_est = la.mat_vec(la.transpose(la.q_to_matrix(ekf.orientation)), (0, 0, 1))
            g_true = la.q_rotate(la.q_conj(data["q_thigh_true"][i]), (0, 0, 1))
            cos = la.clamp(la.dot(la.normalize(g_est), la.normalize(g_true)), -1, 1)
            tilt_sq += math.acos(cos) ** 2
            n_tilt += 1
            fused_sq += (knee_kf.angle - data["knee_true"][i]) ** 2
            n_fused += 1

        rows.append((t, data["knee_true"][i], pose_now, knee_kf.angle, gait.phase, gait.cadence_spm))

    tilt_rmse = math.degrees(math.sqrt(tilt_sq / max(1, n_tilt)))
    fused_rmse = math.degrees(math.sqrt(fused_sq / max(1, n_fused)))
    pose_rmse = math.degrees(math.sqrt(pose_sq / max(1, n_pose)))
    cadence_err = abs(gait.cadence_spm - data["cadence_true_spm"])

    metrics = {
        "tilt_rmse_deg": tilt_rmse,
        "fused_knee_rmse_deg": fused_rmse,
        "pose_only_knee_rmse_deg": pose_rmse,
        "fusion_improvement_pct": 100.0 * (1.0 - fused_rmse / pose_rmse) if pose_rmse else 0.0,
        "cadence_true_spm": data["cadence_true_spm"],
        "cadence_est_spm": gait.cadence_spm,
        "cadence_err_spm": cadence_err,
        "gyro_bias_true": data["gyro_bias_true"],
        "gyro_bias_est": tuple(round(b, 4) for b in ekf.bias),
    }

    if verbose:
        _write_csv(rows)
        print("biomech-teleop  end-to-end pipeline  (SYNTHETIC data, seed fixed)")
        print("-" * 62)
        print(f"IMU MEKF     thigh tilt RMSE        : {tilt_rmse:6.2f} deg")
        print(f"gait AFO     cadence true / est     : {data['cadence_true_spm']:6.1f} "
              f"/ {gait.cadence_spm:6.1f} spm   (err {cadence_err:.2f})")
        print(f"pose+IMU     knee RMSE  pose-only    : {pose_rmse:6.2f} deg")
        print(f"pose+IMU     knee RMSE  fused        : {fused_rmse:6.2f} deg  "
              f"({metrics['fusion_improvement_pct']:.0f}% better)")
        print(f"gyro bias    true / est (rad/s)      : "
              f"{tuple(round(b,3) for b in data['gyro_bias_true'])} / {metrics['gyro_bias_est']}")
        print("-" * 62)
        print("wrote demo/data/pipeline_output.csv")
    return metrics


def _write_csv(rows):
    path = os.path.join(os.path.dirname(__file__), "data", "pipeline_output.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("t,knee_true_rad,pose_knee_rad,fused_knee_rad,gait_phase,cadence_spm\n")
        for t, kt, pn, kf, ph, cad in rows:
            f.write(f"{t:.4f},{kt:.5f},{'' if pn is None else f'{pn:.5f}'},"
                    f"{kf:.5f},{ph:.5f},{cad:.3f}\n")


if __name__ == "__main__":
    run()
