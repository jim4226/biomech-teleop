# biomech-teleop

**Biomechanics-grounded humanoid motion transfer.** Turn markerless human pose
and wearable-IMU signals into filtered joint states, humanoid joint commands,
online gait phase, and clinical joint angles — with a state-estimation and
kinematics core small enough to read top to bottom and unit-tested against
synthetic ground truth.

The estimators here grew out of my biomechanics research (markerless pose
estimation, gait, and knee proprioception) and are the standalone, hardware-free
companion to the interactive Unitree H1 teleoperation demo on my portfolio. No
proprietary pipeline, no patient data — just the math.

```
markerless pose  ─┐
(camera, low rate) │        ┌── IMU orientation EKF ──► filtered orientation + gyro bias
                   ├──►      ├── pose+IMU fusion ──────► smooth, drift-free joint angles
wearable IMU     ─┘          ├── adaptive oscillator ──► gait phase + cadence
(high rate)                  ├── DLS inverse kinematics ► reach targets / retarget
                             └── clinical goniometry ───► knee/elbow ROM + noise floor
                                        │
                                        └──► humanoid joint commands (limit-clamped)
```

- **Zero runtime dependencies.** The Python core is standard-library only; the
  C++ core is Eigen-free and header-only. Both run anywhere, immediately.
- **Real estimation, not a wrapper.** A multiplicative quaternion EKF with online
  gyro-bias estimation, damped-least-squares IK with manipulability tracking, an
  adaptive-frequency oscillator for gait phase, and a per-joint complementary
  Kalman fusion — each derived in [`docs/math.md`](docs/math.md).
- **Two implementations, one set of conventions.** Python (`python/`) for clarity
  and tests; C++17 (`cpp/`) for the embedded path. Identical quaternion, frame,
  and filter conventions.
- **A ROS 2 layer** (`ros2/`) wraps the core into a live perception → estimation →
  command graph that runs end-to-end with no hardware.

---

## Results (reproducible, synthetic)

`python3 demo/run_pipeline.py` runs the whole stack on a deterministic synthetic
walking sequence (normative gait + sensor noise, fixed seed) and reports error
against the known ground truth:

| Stage | Estimator | Result |
|---|---|---|
| IMU orientation | quaternion MEKF | thigh-tilt RMSE **0.26°** |
| Gait phase | adaptive oscillator | cadence **114.0** true / **113.0** est spm (err ~1 spm) |
| Pose+IMU fusion | per-joint Kalman | knee RMSE **3.06° → 0.50°** (84% better than pose alone) |
| Gyro bias | MEKF | true `(0.030, −0.020, 0.015)` → est `(0.031, −0.020, 0.007)` rad/s |

The z-axis bias converges only partway *by design*: in sagittal walking that axis
is weakly observable, and the filter honestly reports the higher uncertainty
rather than inventing a value.

<p align="center">
  <img src="demo/figures/fusion_knee.png" width="70%" alt="Pose+IMU knee-angle fusion"><br>
  <img src="demo/figures/ekf_orientation.png" width="70%" alt="MEKF orientation and gyro-bias convergence">
</p>

Regenerate the figures with `python3 demo/make_figures.py` (needs `matplotlib`;
the library itself does not).

---

## Quickstart

```bash
# Python core — zero runtime dependencies
python3 -m pip install -e .                       # run from the repository root
python3 -m unittest discover -s python/tests -v  # 50 tests
python3 demo/run_pipeline.py                      # end-to-end metrics

# C++ core — header-only, no Eigen
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure
./cpp/build/biomech_demo
```

Use the library:

```python
from biomech_teleop.imu_ekf import ImuEkf
from biomech_teleop.kinematics import planar_arm
from biomech_teleop.gait import GaitPhaseEstimator

ekf = ImuEkf()
ekf.predict(gyro_rad_s, dt)          # high-rate gyro
ekf.update_accel(accel_m_s2)         # gravity reference
roll, pitch, yaw = ekf.euler_rpy()

arm = planar_arm([0.5, 0.4, 0.3])
q, stats = arm.solve_ik(target=(0.6, 0.5, 0.0))   # damped-least-squares IK
print(stats.err, stats.manip, stats.reachable)

gait = GaitPhaseEstimator(freq_hz0=0.9)
phase = gait.update(knee_angle, dt)  # -> [0,1) cycle phase; gait.cadence_spm
```

---

## What's inside

| Module | Purpose | Key API |
|---|---|---|
| `linalg` | 3-vectors, Hamilton quaternions, small dense matrices | `q_mul`, `q_from_rotvec`, `inverse` |
| `imu_ekf` | multiplicative quaternion EKF (orientation + gyro bias) | `ImuEkf.predict/update_accel/update_heading` |
| `pose_imu_fusion` | per-joint Kalman fusion of pose angle + IMU rate | `JointKalman`, `MultiJointFusion` |
| `kinematics` | serial-chain FK, geometric Jacobian, DLS IK | `SerialChain.solve_ik`, `.manipulability` |
| `gait` | adaptive-frequency oscillator for gait phase / cadence | `AdaptiveOscillator`, `GaitPhaseEstimator` |
| `goniometry` | clinical joint flexion from pose landmarks, with a noise floor | `clinical_angles`, `GoniometryTracker` |
| `retarget` | markerless pose → humanoid joint targets (mirror teleop) | `retarget_to_h1` |
| `normative_gait` | normative sagittal gait curves (Perry/Winter), cited | `sample`, `h1_leg_targets` |
| `models.h1` | approximate Unitree H1-class joint limits & arm chain | `H1_JOINT_LIMITS`, `right_arm_chain` |

The C++ core (`cpp/include/biomech/`) mirrors `linalg`, `imu_ekf`, `kinematics`,
and `gait`. The ROS 2 nodes (`ros2/`) wrap them — see [`ros2/README.md`](ros2/README.md).

---

## Design notes & honesty

- **Everything is tested against synthetic ground truth**, so the numbers above
  are checked, not asserted. See `python/tests/` and `cpp/tests/`.
- **Synthetic data is labeled synthetic.** The demo generates its signals from
  published *normative* gait descriptors (Perry & Burnfield 2010; Winter 2009)
  plus noise — it is not measured from any subject, and every figure says so.
- **The H1 arm segment lengths are approximate round numbers**, not the vendor
  URDF, and are documented as such in `models/h1.py`.
- **No proprietary content.** This is a clean-room implementation of standard
  estimators; it contains no lab pipeline, no clinical data, and no third-party
  IP.

See [`docs/architecture.md`](docs/architecture.md), [`docs/math.md`](docs/math.md),
and [`docs/provenance.md`](docs/provenance.md).

## License

MIT — see [`LICENSE`](LICENSE). Normative gait descriptors are reproduced from
the cited literature as a compact reference; the adaptive oscillator follows
Righetti, Buchli & Ijspeert (Physica D, 2006).
