# Architecture

`biomech-teleop` turns two markerless/wearable input streams — camera pose
landmarks and body-worn IMU signals — into filtered joint states, humanoid joint
commands, online gait phase, and clinical joint angles. This document describes
the data flow, the modules, how the four layers (Python core, C++ core, ROS 2,
demo) relate, and the design principles.

The estimator math is derived in [`math.md`](math.md).

---

## Data flow

Two input streams fan out through the estimators to two kinds of output —
**robot commands** (teleoperation) and **clinical readouts** (measurement):

```
   INPUTS                    ESTIMATORS                          OUTPUTS
 ┌──────────────┐
 │ markerless   │  landmarks   ┌─────────────────────┐
 │ pose         │─────────────►│ pose_landmarks      │ torso body-frame
 │ (camera,     │              │  (33-pt topology)   │
 │  low rate)   │      ┌───────┴─────────────────────┴────────┐
 └──────────────┘      │                                      │
                       ▼                  ▼                   ▼
             ┌──────────────────┐  ┌──────────────┐  ┌────────────────┐
             │ goniometry       │  │ retarget     │  │ pose_imu_fusion│
             │ knee/elbow ROM   │  │ pose → H1    │  │ [θ,θ̇] Kalman   │◄─┐
             │  + noise floor   │  │  joint targ. │  │ (per joint)    │  │
             └────────┬─────────┘  └──────┬───────┘  └───────┬────────┘  │
                      │                   │                  │           │
 ┌──────────────┐     │                   │                  ▼           │
 │ wearable IMU │     │            ┌───────▼────────┐  ┌────────────┐    │
 │ gyro + accel │─────┼───────────►│ models.h1      │  │ gait       │    │
 │ (high rate)  │     │            │ limit clamp    │  │ AFO (Hopf) │    │
 └──────┬───────┘     │            │ + arm chain/IK │  │ phase,     │    │
        │             │            └───────┬────────┘  │ cadence    │    │
        │ gyro/accel  │                    │           └─────┬──────┘    │
        ▼             │                    ▼                 │           │
 ┌──────────────┐     │            ┌────────────────┐        │           │
 │ imu_ekf      │     │            │ H1 joint       │        │           │
 │ MEKF: quat + │─────┘            │ commands       │        │           │
 │ gyro bias    │  orientation     │ (limit-safe)   │        │           │
 └──────────────┘                  └────────────────┘        │           │
        │                                                     │           │
        └── joint rate (via IMU pair) ────────────────────────┼───────────┘
                                                              ▼
                                                    CLINICAL READOUTS
                                              (ROM, gait phase, cadence,
                                               stride time, noise floor)

 kinematics (FK / geometric Jacobian / DLS IK) underlies retarget & models.h1;
 linalg (Vec3 / Hamilton quaternion / small dense matrix) underlies everything.
```

Two paths through the graph:

* **Teleoperation:** pose landmarks → `retarget` → `models.h1` limit clamp → H1
  joint commands; `kinematics` supplies the reach/IK path when a Cartesian target
  is used instead of a direct joint mapping.
* **Measurement:** pose → `goniometry` (ROM + noise floor); pose angle + IMU rate
  → `pose_imu_fusion` → `gait` (phase / cadence). `imu_ekf` supplies segment
  orientation and observable gyro bias.

---

## Modules (Python core, `python/biomech_teleop/`)

Every module is standard-library only and unit-tested in `python/tests/`.

| Module | Purpose | Key public API |
|---|---|---|
| `linalg` | 3-vectors, Hamilton quaternions (scalar-first, body→world), small row-major matrices with Gauss–Jordan inverse | `q_mul`, `q_from_rotvec`, `q_to_rotvec`, `q_rotate`, `q_to_matrix`, `inverse`, `symmetrize` |
| `imu_ekf` | Multiplicative quaternion EKF: orientation + online gyro-bias, motion-adaptive accel noise, Joseph update | `ImuEkf.predict`, `.update_accel`, `.update_heading`, `.orientation`, `.euler_rpy`, `.attitude_sigma` |
| `pose_imu_fusion` | Per-joint Kalman fusion of pose and IMU data, with an optional constant-offset model | `JointKalman.predict/update_angle/update_rate`, `MultiJointFusion`, `RateBiasFilter.predict/update_angle` |
| `kinematics` | Serial revolute chain: FK, geometric position Jacobian, damped-least-squares IK, Yoshikawa manipulability | `SerialChain.fk`, `.jacobian`, `.manipulability`, `.solve_ik`; `planar_arm` |
| `gait` | Adaptive-frequency Hopf oscillator + DC-removal/amplitude-normalization front end for online gait phase & cadence | `AdaptiveOscillator.update`, `GaitPhaseEstimator.update`, `.phase`, `.cadence_spm`, `.stride_time_s` |
| `goniometry` | Markerless clinical goniometry: knee/elbow flexion from landmarks, running 1σ repeatability, session peak ROM | `flexion_deg`, `clinical_angles`, `GoniometryTracker.update` |
| `retarget` | Mirror-teleop mapping of one pose frame to H1 shoulder/elbow/torso/squat joint targets, limit-clamped | `retarget_to_h1` → `RetargetResult` |
| `normative_gait` | Normative sagittal hip/knee/ankle curves (mean ± 1 SD), cyclic Catmull–Rom sampling, H1 leg playback | `sample`, `sample_band`, `h1_leg_targets`, `NORMATIVE_GAIT` |
| `pose_landmarks` | MediaPipe-style 33-landmark conventions; Gram–Schmidt torso body-frame construction | `Landmark`, `body_frame`, `visible`, landmark index constants |
| `models.h1` | Approximate Unitree H1-class joint travel limits and a 4-DOF right-arm chain for IK demos | `H1_JOINT_LIMITS`, `right_arm_chain`, `clamp_to_limits` |

Dependency shape: `linalg` is the leaf everything imports; `kinematics` and
`imu_ekf`/`pose_imu_fusion` build on it; `pose_landmarks` underlies `goniometry`
and `retarget`; `retarget` and `normative_gait` depend on `models.h1`.

---

## Layers and how they relate

```
             ┌───────────────────────────────────────────────┐
             │  Python core   python/biomech_teleop/          │  reference impl,
             │  stdlib only · fully unit-tested               │  clarity + tests
             └───────────────────────────────────────────────┘
                 ▲                         ▲               ▲
   same conventions,                       │ imports       │ imports
   independently tested                    │               │
                 │                         │               │
   ┌─────────────┴───────────┐   ┌─────────┴──────┐  ┌─────┴─────────────┐
   │ C++ core  cpp/include/  │   │ ROS 2 layer    │  │ Demo  demo/       │
   │ biomech/*.hpp           │   │ ros2/...       │  │ synthetic pipeline│
   │ header-only C++17,      │   │ rclpy nodes    │  │ + figures         │
   │ no Eigen                │   │ wrap core      │  │ (matplotlib opt.)  │
   └─────────────────────────┘   └────────────────┘  └───────────────────┘
```

* **Python core** — the reference implementation. Standard library only (`math`),
  no build step, runs anywhere a Python 3.8+ interpreter does.

* **C++ core** (`cpp/include/biomech/`) — header-only C++17, Eigen-free, mirroring
  a subset of the Python core for an embedded path: `linalg.hpp` (Vec3 / Quat /
  fixed-size `Mat<R,C>`), `imu_ekf.hpp` (the MEKF), `dls_ik.hpp` (FK / Jacobian /
  DLS IK), `gait_oscillator.hpp` (the AFO). **Conventions match the Python core
  exactly** — same Hamilton scalar-first quaternion, same body→world frame, same
  filter structure — and it is exercised by `cpp/tests/` via CTest. Not every
  Python module is ported (e.g. `pose_imu_fusion`, `goniometry`, `retarget`,
  `normative_gait` are Python-only; `ImuEkf::update_heading` and
  `attitude_sigma` are not in the C++ port).

* **ROS 2 layer** (`ros2/biomech_teleop_ros/`) — `ament_python` package of `rclpy`
  nodes that wrap the Python core into a live perception → estimation → command
  graph using only standard message types (`sensor_msgs`, `geometry_msgs`,
  `std_msgs`), so it needs no message generation. Nodes:

  | Node | Subscribes | Publishes | Core class |
  |---|---|---|---|
  | `pose_source` | – | `Imu`, two `JointState` | (synthetic replay) |
  | `imu_estimator` | `sensor_msgs/Imu` | `QuaternionStamped`, `Vector3Stamped` | `ImuEkf` |
  | `joint_fusion` | two `sensor_msgs/JointState` | `sensor_msgs/JointState` | `MultiJointFusion` |
  | `gait` | `sensor_msgs/JointState` | `std_msgs/Float64MultiArray` | `GaitPhaseEstimator` |
  | `retarget` | `sensor_msgs/JointState` | `sensor_msgs/JointState` | `models.h1.clamp_to_limits` |

  `teleop_offline.launch.py` wires all five so `ros2 launch biomech_teleop_ros
  teleop_offline.launch.py` runs end-to-end with **no hardware** — `pose_source`
  is a deterministic *synthetic* replay (normative gait + noise). The
  `_ensure_core_importable` shim adds the repo's `python/` to `sys.path` so the
  nodes find the core straight from a source checkout. This directory is not
  exercised by CI (which is hardware- and ROS-free); the core it wraps is.

* **Demo** (`demo/`) — `synthetic.py` generates a self-consistent walking
  sequence from the Perry/Winter normative curves plus fixed-seed noise;
  `run_pipeline.py` runs the whole stack and reports error metrics against the
  known ground truth (thigh-tilt RMSE, cadence error, fused-vs-pose-only knee
  RMSE), writing `demo/data/pipeline_output.csv`; `make_figures.py` renders the
  figures (the only place `matplotlib`/`numpy` are used, via the optional `demo`
  extra — the library and its tests need neither).

---

## Design principles

* **Zero-dependency core.** The Python core imports nothing outside the standard
  library; the C++ core is header-only and Eigen-free. Both run immediately, with
  no build step (Python) or a single-header drop-in (C++). This is a deliberate
  auditability choice — the estimators are small enough to read top to bottom.

* **Two implementations, one set of conventions.** Python for clarity and tests,
  C++17 for the embedded path, with identical quaternion, frame, and filter
  conventions so results agree. Each is independently unit-tested rather than one
  being trusted because the other passes.

* **Everything is unit-tested against synthetic ground truth.** Because the test
  signals are generated (a controlled synthetic IMU, a closed-form planar arm,
  a pure sinusoidal drive), the tests assert that each estimator *recovers the
  known truth* — the MEKF drives its tilt error and covariance down and estimates
  the observable gyro bias; FK matches the 2R closed form; the AFO locks to a
  known drive frequency and re-locks after a step; fusion beats pose-only RMSE.
  Numbers are checked, not asserted.

* **Honest labeling of synthetic vs normative-literature data.** The demo and the
  ROS `pose_source` node are **synthetic** and say so in their docstrings and
  console output. The gait curves in `normative_gait` are reproduced from the
  clinical literature as a compact **normative reference** (mean ± 1 SD), *not*
  measured from any subject, and are cited inline:

  > Perry J, Burnfield JM. *Gait Analysis: Normal and Pathological Function*, 2nd
  > ed., SLACK, 2010. · Winter DA. *Biomechanics and Motor Control of Human
  > Movement*, 4th ed., Wiley, 2009.

  Retargeting a robot to these curves is labeled kinematic playback only.

* **Honest labeling of approximate model parameters.** The H1 arm segment lengths
  (`UPPER_ARM = FOREARM = 0.30 m`) are approximate round numbers for a humanoid of
  the H1's scale, documented as such — enough to exercise the IK and retargeting,
  not a substitute for the manufacturer URDF.

* **Honest reporting of observability.** The filters expose their own uncertainty
  rather than inventing values: gravity fixes only tilt, so yaw is left
  unobservable without a heading reference; a gyro-bias axis that is weakly
  observable in sagittal walking converges only partway, and the covariance says
  so.

The adaptive oscillator follows Righetti, Buchli & Ijspeert (*Physica D* 216(2),
2006), cited in `gait.py` and `CITATION.cff`.
