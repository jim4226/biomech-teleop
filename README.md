# biomech-teleop

**When does a simpler knee tracker beat a Kalman filter?** On ten synthetic
walks the original filter averaged **0.39°** of error at camera frames,
compared with **0.72°** for a fixed blend of the same two sensors. When the
camera went dark for two seconds with a steady rate offset, the ranking
flipped. I added a filter that estimates the offset, then tested where it fails.

[Replay a camera dropout](https://jim4226.github.io/jim4226/biomech-teleop/) · [Compare all six conditions](docs/benchmark.md) · [Inspect 200 rows of scores](docs/knee-scores.csv) · [Run it yourself](#quickstart)

**After the camera returns**, can a tracker tell that the offset changed?
In a [separate recovery test](docs/recovery.md), monitoring camera residuals
reduced three-second RMSE by 31.5% to 53.8% against the fixed-offset filter.
The simple blend still won every reversal trial in that window. A temporary
camera error fooled the monitor on 23 of 24 walks.

**What if the camera is wrong?** In a [new paired test](docs/camera-return.md)
on 24 fresh walks with both signs of the rate offset, a one-second camera
shift triggered restarts on **47/48 runs** with that monitor and **4/48**
with a new guard. The guard reacted more slowly to genuine reversals at
the start of the outage. The simple blend still won those first three seconds.

**All inputs in these tests are synthetic.** Every method starts at the
first observed pose. Real-world accuracy and robot safety remain untested.

[Jaron Mohammed](CITATION.cff) developed the library with
[Claude assistance](https://github.com/jim4226/biomech-teleop/commit/849f46ae7a9c463c69f7e15df713ecb03c6915c6).
Alongside the [Python filter](python/biomech_teleop/pose_imu_fusion.py) and
[offline demo](demo/run_pipeline.py), the library includes gait phase estimation,
inverse kinematics and pose mapping for a humanoid model.

[Data sources](docs/provenance.md) · [Equations](docs/math.md) · [Tests](python/tests) · [Cite](CITATION.cff) · [MIT license](LICENSE) · [![CI](https://github.com/jim4226/biomech-teleop/actions/workflows/ci.yml/badge.svg)](https://github.com/jim4226/biomech-teleop/actions/workflows/ci.yml)

## Quickstart

Use Git and Python 3.8 or newer. The demos and Python tests require no
package installation or data download.

```bash
git clone -b feat/camera-return-evidence https://github.com/jim4226/biomech-teleop.git
cd biomech-teleop
python3 demo/run_pipeline.py
python3 demo/benchmark.py
python3 -m unittest discover -s python/tests
```

The pipeline runs a single synthetic walk and writes `demo/data/pipeline_output.csv`.
The CSV contains time in seconds, angles in radians, gait phase and cadence.
A blank pose value means that no pose measurement was available at that time.

The benchmark runs all six conditions and prints mean root mean square error
(RMSE). Pass `--out scores.json` or `--csv scores.csv` to create a new file.
The test suite regenerates every row and compares it to the published scores.

Run `python3 demo/recovery.py` separately for the five-method comparison
on 24 fresh walks. The [pre-run protocol](docs/recovery-protocol.md)
defines the thresholds. The [recovery timeline](docs/recovery.md) and
[per-seed results](docs/recovery-scores.csv) include the failures.

Run `python3 demo/return_test.py` for the opt-in camera-return guard and
three controls. [All 384 rows](docs/camera-return-scores.csv) include the
simultaneous faults and persistent camera shift.

## What changed the result?

![During a simulated camera outage, the bias filter wins with steady offsets. The simple blend wins if the offset changes sign.](demo/figures/rate_bias.png)

All columns give mean per-walk RMSE in degrees. Each row uses the same
timestamps for all three estimators. Lower is better.

| Scored interval | Simple blend | Original Kalman | Estimates bias |
|---|---:|---:|---:|
| Ordinary camera frames | 0.722 | **0.393** | 0.443 |
| Camera gap with no added bias | 0.540 | **0.394** | 0.545 |
| Camera gap with +0.02 rad/s bias | 2.019 | 4.733 | **0.547** |
| Camera gap with −0.02 rad/s bias¹ | 1.312 | 4.236 | **0.386** |
| Camera gap with a reversal at the start | **0.926** | 2.355 | 2.510 |

¹ Both constant offsets apply throughout the walk. The last two rows use
ten new seeds and a different cadence. Only the two seconds without camera
frames are scored in the last four rows. The [full results](docs/benchmark.md)
also cover late frames and the first second after the camera returns.

`JointKalman` remains the default in the original demonstration. The optional
`RateBiasFilter` can learn a constant offset from previous poses. A sudden
change while the camera is unavailable breaks that assumption.

## Reproduce the original walk

![Synthetic knee flexion from 20 to 26 seconds. The fused estimate follows the known curve between noisy pose samples.](demo/figures/fusion_knee.png)

The [generator](demo/synthetic.py) adds noise and pose dropouts to
[reference gait curves](python/biomech_teleop/normative_gait.py) after Perry &
Burnfield (2010) and Winter (2009). With seed `20260722`, the [pipeline](demo/run_pipeline.py)
skips the first four seconds. Raw pose and the original filter score **3.06°**
and **0.50°** on the same 1,114 camera frames. The original filter also
scores **0.50°** across all 8,199 IMU ticks. The simulated knee rate is
derived from the same reference curve used for scoring.

<details>
<summary>Check both errors at matching timestamps from the CSV</summary>

Run this Python snippet from the repository root after the demo.

```python
import csv
import math

with open("demo/data/pipeline_output.csv", newline="") as f:
    frames = [r for r in csv.DictReader(f) if float(r["t"]) > 4 and r["pose_knee_rad"]]

for key in ("pose_knee_rad", "fused_knee_rad"):
    errors = [float(r[key]) - float(r["knee_true_rad"]) for r in frames]
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
    print(key, len(errors), f"{math.degrees(rmse):.2f}°")
```

</details>

The estimated thigh tilt has an RMSE of 0.26°. The final cadence estimate is
113.0 steps/min against a reference of 114.0. The z-axis gyro bias converges
only partway because this motion provides little information about that axis.

The [Unitree H1 model](python/biomech_teleop/models/h1.py) uses approximate
arm lengths. The knee experiment does not test robot control or safety.

### Figures (optional)

Use a virtual environment for the plotting dependencies. The last command
regenerates the PNGs in `demo/figures/`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[demo]"
python demo/make_figures.py
```

### C++ core (optional)

Use CMake 3.16 or newer and a C++17 compiler. The header-only core has no
external library dependencies.

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
(cd cpp/build && ctest --output-on-failure)
./cpp/build/biomech_demo
```

The [Makefile](Makefile) provides `make test` (Python and C++ tests),
`make demo`, `make figures` and `make cpp-demo`.

## Using the library

For imports outside the demo, run `python -m pip install -e .` in an
activated virtual environment. The optional figures setup already includes
this install.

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
| `pose_imu_fusion` | per-joint pose and IMU fusion, optional bias estimation and recovery | `JointKalman`, `MultiJointFusion`, `RateBiasFilter`, `InnovationResetFilter` |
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
python/tests/            analytical tests and synthetic replay checks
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

- [Architecture and data flow](docs/architecture.md)
- [Derivations for the EKF, fusion, IK and oscillator](docs/math.md)
- [Provenance of the synthetic signals and gait curves](docs/provenance.md)

## References

- *Dynamic Hebbian learning in adaptive frequency oscillators*, Physica D:
  Nonlinear Phenomena 216(2), 2006 (the gait-phase oscillator).
- *Gait Analysis: Normal and Pathological Function*, 2nd ed., SLACK, 2010, and
  *Biomechanics and Motor Control of Human Movement*, 4th ed., Wiley, 2009
  (normative gait curves used to synthesise the demo data).

## License

MIT, see [`LICENSE`](LICENSE). To cite this software, see
[`CITATION.cff`](CITATION.cff).
