# biomech-teleop

[![ci](https://github.com/jim4226/biomech-teleop/actions/workflows/ci.yml/badge.svg)](https://github.com/jim4226/biomech-teleop/actions/workflows/ci.yml)

A small, readable library that turns markerless human pose and wearable-IMU
signals into filtered joint angles, gait phase, clinical joint angles and
limit-clamped humanoid (Unitree H1-class) joint commands. It has a
standard-library-only Python core, a header-only C++17 core with the same
conventions, and an optional ROS 2 wrapper.

<p align="center">
  <img src="demo/figures/fusion_knee.png" width="75%" alt="Pose + IMU fusion of a synthetic knee-angle signal: noisy pose samples, fused estimate and ground truth">
</p>

*Synthetic data. The figure is produced by `demo/make_figures.py` from the same
fixed-seed walking sequence the demo uses.*

## Status

- Everything runs on **synthetic data**: normative gait curves from the
  literature plus fixed-seed sensor noise. No human recordings are included.
- It has **not been run on a physical robot or real sensors**. The H1 arm
  segment lengths are approximate round numbers, not the vendor URDF
  (see `python/biomech_teleop/models/h1.py`).
- The ROS 2 package is not built or tested in CI.

## Quickstart

Needs Python 3.8 or newer. The core has no runtime dependencies.

```bash
git clone https://github.com/jim4226/biomech-teleop.git
cd biomech-teleop
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

python -m unittest discover -s python/tests     # 50 tests
python demo/run_pipeline.py                     # end-to-end demo on synthetic data
```

On a clean machine this took about 10 seconds in total (install about 4 s, tests
about 1 s, demo about 1.5 s). The demo prints:

```
biomech-teleop  end-to-end pipeline  (SYNTHETIC data, seed fixed)
--------------------------------------------------------------
IMU MEKF     thigh tilt RMSE        :   0.26 deg
gait AFO     cadence true / est     :  114.0 /  113.0 spm   (err 1.04)
pose+IMU     knee RMSE  pose-only    :   3.06 deg
pose+IMU     knee RMSE  fused        :   0.50 deg  (84% better)
gyro bias    true / est (rad/s)      : (0.03, -0.02, 0.015) / (0.0314, -0.0199, 0.0071)
--------------------------------------------------------------
wrote demo/data/pipeline_output.csv
```

The z-axis gyro bias converges only partway: in sagittal-plane walking that
axis is weakly observable, so the filter keeps a higher uncertainty there.

### Figures (optional)

```bash
pip install -e ".[demo]"          # adds matplotlib and numpy
python demo/make_figures.py       # rewrites demo/figures/*.png
```

### C++ core (optional)

Needs CMake 3.16 or newer and a C++17 compiler; no Eigen or other libraries.

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure   # prints "100% tests passed"
./cpp/build/biomech_demo
```

The `Makefile` wraps these: `make test` (Python and C++ tests), `make demo`,
`make figures`, `make cpp-demo`.

## Using the library

```python
from biomech_teleop.imu_ekf import ImuEkf
from biomech_teleop.kinematics import planar_arm
from biomech_teleop.gait import GaitPhaseEstimator

ekf = ImuEkf()
ekf.predict((0.01, 0.0, 0.0), 0.01)     # gyro (rad/s), dt (s)
ekf.update_accel((0.0, 0.0, 9.81))      # accelerometer (m/s^2) as gravity reference
roll, pitch, yaw = ekf.euler_rpy()

arm = planar_arm([0.5, 0.4, 0.3])
q, stats = arm.solve_ik(target=(0.6, 0.5, 0.0))   # damped-least-squares IK
print(stats.err, stats.manip, stats.reachable)

gait = GaitPhaseEstimator(freq_hz0=0.9)
phase = gait.update(10.0, 0.01)         # knee angle (deg), dt -> phase in [0, 1)
print(gait.cadence_spm)
```

## What's inside

| Module | Purpose | Key API |
|---|---|---|
| `linalg` | 3-vectors, Hamilton quaternions, small dense matrices | `q_mul`, `q_from_rotvec`, `inverse` |
| `imu_ekf` | multiplicative quaternion EKF (orientation + gyro bias) | `ImuEkf.predict/update_accel/update_heading` |
| `pose_imu_fusion` | per-joint Kalman fusion of pose angle + IMU rate | `JointKalman`, `MultiJointFusion` |
| `kinematics` | serial-chain FK, geometric Jacobian, DLS IK | `SerialChain.solve_ik`, `.manipulability` |
| `gait` | adaptive-frequency oscillator for gait phase and cadence | `AdaptiveOscillator`, `GaitPhaseEstimator` |
| `goniometry` | clinical joint flexion from pose landmarks, with a noise floor | `clinical_angles`, `GoniometryTracker` |
| `retarget` | markerless pose to humanoid joint targets (mirror teleop) | `retarget_to_h1` |
| `normative_gait` | normative sagittal gait curves from the literature | `sample`, `h1_leg_targets` |
| `models.h1` | approximate H1-class joint limits and arm chain | `H1_JOINT_LIMITS`, `right_arm_chain` |

```
markerless pose  ─┐
(camera, low rate) │        ┌── IMU orientation EKF ──► filtered orientation + gyro bias
                   ├──►      ├── pose+IMU fusion ──────► smooth joint angles
wearable IMU     ─┘          ├── adaptive oscillator ──► gait phase + cadence
(high rate)                  ├── DLS inverse kinematics ► reach targets / retarget
                             └── clinical goniometry ───► knee/elbow angles + noise floor
                                        │
                                        └──► humanoid joint commands (limit-clamped)
```

## Project layout

```
python/biomech_teleop/   Python core (standard library only)
python/tests/            50 unit tests against synthetic ground truth
cpp/include/biomech/     header-only C++17 core (linalg, EKF, IK, gait oscillator)
cpp/tests/, cpp/src/     C++ test harness and demo
demo/                    synthetic data generator, end-to-end pipeline, figure script
demo/figures/            figures used in this README and the docs
ros2/                    ROS 2 (rclpy) package wrapping the core; see ros2/README.md
docs/                    architecture, derivations (math.md), data provenance
```

## ROS 2 (optional, not required)

`ros2/biomech_teleop_ros` wraps the core into a pose source → IMU estimator →
joint fusion → gait / retarget node graph, driven by a synthetic replay node so
it needs no camera or IMU. It is written for ROS 2 Humble and uses only
standard message types. It is not part of CI and was not built for this README.
Build instructions are in [`ros2/README.md`](ros2/README.md).

## Documentation

- [`docs/architecture.md`](docs/architecture.md): how the pieces fit together
- [`docs/math.md`](docs/math.md): derivations for the EKF, fusion, IK and oscillator
- [`docs/provenance.md`](docs/provenance.md): what is synthetic, what comes from the literature

## References

- *Dynamic Hebbian learning in adaptive frequency oscillators*, Physica D:
  Nonlinear Phenomena 216(2), 2006 (the gait-phase oscillator).
- *Gait Analysis: Normal and Pathological Function*, 2nd ed., SLACK, 2010, and
  *Biomechanics and Motor Control of Human Movement*, 4th ed., Wiley, 2009
  (normative gait curves used to synthesise the demo data).

## License

MIT, see [`LICENSE`](LICENSE). To cite this software, see
[`CITATION.cff`](CITATION.cff).
