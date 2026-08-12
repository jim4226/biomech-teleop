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

## Measured-data evaluation (PhysioNet, plan 1.1.0)

The repository also contains a prespecified analysis plan and completed
measured-data evaluation using the PhysioNet multimodal gait dataset. It asks
whether the existing causal oscillator can estimate cadence and
force-plate-calibrated gait phase from the exact Xsens `Right Knee
Flexion/Extension` channel in unseen participants. The design holds subjects
out across five folds and covers 54 healthy adults at three treadmill speeds
(162 expected trials).

This plan is **not externally preregistered**. Version 1.1.0 was frozen before
the full-cohort run, after schema and diagnostic preflight checks on ten
disclosed trials: `S1_0.5`, `S1_0.75`, `S1_1`, `S10_0.5`, `S10_0.75`, `S10_1`,
`S35_0.75`, `S59_0.5`, `S59_0.75`, and `S59_1`. Those checks did not include
fold-level parameter selection or a full-cohort aggregate.

| Prespecified outcome | Point estimate (participant-bootstrap 95% CI) | Target | Result |
|---|---:|---:|---|
| Cadence MAE | **1.090** [0.992, 1.187] steps/min | < 5 | Pass |
| Force-calibrated circular phase MAE | **4.339** [4.051, 4.701]% cycle | < 10% | Pass |
| Trial QC pass rate | **158/162 = 97.53%** [95.06%, 99.38%] | >= 90% | Pass |

All three prespecified point-estimate targets passed. The optional secondary
event results were 24.68 ms force-calibrated foot-contact timing MAE and 0.969
F1 at 100 ms. Four trials failed explicit QC (three implausible stride
intervals and one insufficient-calibration-events failure); performance metrics
therefore use the 158 passing trials and are conditional on trial QC, while the
QC rate retains all 162 expected trials. See the
[public aggregate artifact](benchmarks/physionet_gait/results_v1.1.0.json) for
confidence intervals, per-speed results, and the exact aggregation semantics.

The final plan uses Xsens `Frame` values as the 60-Hz clock, derives vertical-GRF
**foot-contact onsets** without claiming anatomical heel-first events, calibrates
phase only on seconds 5-10, and scores seconds 10-50. A calibration is rejected
when its circular resultant length is below 0.5; this phase-concentration guard
prevents a dispersed calibration from defining an arbitrary offset and is part
of the disclosed version 1.1 amendment. Timing and F1 are explicitly
force-calibrated and use one-to-one matching that first maximizes match count,
then minimizes total timing error.

Before producing metrics, the cohort runner verified the pinned official
checksum manifest, the IMU archive, all 162 extracted cohort joint-angle files
against their archive members, and all 162 force-plate inputs. Only aggregate
results, QC counts, and confidence intervals are publicly released. See the
[full plan](docs/physionet-gait.md), [benchmark artifacts](benchmarks/physionet_gait/),
and [data boundary](THIRD_PARTY_DATA.md).

---

## Quickstart

```bash
# Python core — zero runtime dependencies
python3 -m pip install -e .                       # run from the repository root
python3 -m unittest discover -s python/tests -v  # full Python test suite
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

- **Everything is tested against synthetic ground truth**, and the headline
  values above are regression-asserted at their displayed precision. See
  `python/tests/test_demo_regression.py` and `cpp/tests/`.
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
