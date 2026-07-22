# biomech_teleop_ros

ROS 2 (rclpy) nodes that wrap the [`biomech-teleop`](../README.md) core into a
live perception → estimation → command graph. The package uses only standard
message types (`sensor_msgs`, `geometry_msgs`, `std_msgs`), so it builds with
`ament_python` and needs no message generation.

> Tested against the **ROS 2 Humble** API. This directory is **not** exercised by
> the repository's CI (which is hardware- and ROS-free); the pure-Python core it
> wraps *is* fully unit-tested. Build it in a ROS 2 environment as below.

## Graph

```
pose_source ──/imu/data──────────► imu_estimator ──► /imu/orientation, /imu/gyro_bias
     │                                                   (quaternion MEKF)
     ├──/pose/joint_states──┐
     └──/imu/joint_rates────┴──────► joint_fusion ──► /fused/joint_states
                                        (per-joint Kalman)   │
                                                             ├─► gait     ──► /gait
                                                             │      (adaptive oscillator)
                                                             └─► retarget ──► /h1/joint_commands
                                                                    (H1 limit clamp)
```

`pose_source` is a **synthetic** replay node (deterministic normative gait + noise),
so the whole graph runs with no camera and no IMU.

## Build & run

```bash
# 1. make the standard-library core importable inside the ROS environment
pip install -e ..            # installs the biomech_teleop package (zero deps)

# 2. build just this package in your colcon workspace
colcon build --packages-select biomech_teleop_ros
source install/setup.bash

# 3. launch the offline end-to-end graph
ros2 launch biomech_teleop_ros teleop_offline.launch.py
```

Inspect the outputs:

```bash
ros2 topic echo /gait                # [phase, cadence_spm, freq_hz]
ros2 topic echo /imu/orientation     # filtered thigh orientation
ros2 topic echo /h1/joint_commands   # limit-clamped H1 joint targets
```

## Nodes

| Executable      | Subscribes                              | Publishes                          | Core class |
|-----------------|-----------------------------------------|------------------------------------|------------|
| `pose_source`   | –                                       | `Imu`, two `JointState`            | (synthetic) |
| `imu_estimator` | `sensor_msgs/Imu`                       | `QuaternionStamped`, `Vector3Stamped` | `ImuEkf` |
| `joint_fusion`  | two `sensor_msgs/JointState`            | `sensor_msgs/JointState`           | `MultiJointFusion` |
| `gait`          | `sensor_msgs/JointState`                | `std_msgs/Float64MultiArray`       | `GaitPhaseEstimator` |
| `retarget`      | `sensor_msgs/JointState`                | `sensor_msgs/JointState`           | `models.h1.clamp_to_limits` |

To drive `imu_estimator` / `joint_fusion` from real hardware, publish a real
`sensor_msgs/Imu` on `/imu/data` and pose-derived joint angles on
`/pose/joint_states` in place of `pose_source`.
