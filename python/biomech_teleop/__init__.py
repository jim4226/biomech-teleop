"""biomech-teleop: biomechanics-grounded humanoid motion transfer.

A dependency-free (standard-library only) toolkit that turns markerless human
pose + wearable-IMU signals into filtered joint states, robot joint commands,
gait phase, and clinical joint angles. Every estimator is small enough to read
top to bottom and is unit-tested against synthetic ground truth.

Modules
-------
linalg            3-vectors, Hamilton quaternions, small dense matrices
imu_ekf           quaternion multiplicative EKF for IMU orientation + gyro bias
pose_imu_fusion   per-joint Kalman fusion of low-rate pose angle + high-rate IMU rate
kinematics        serial-chain FK, geometric Jacobian, damped-least-squares IK
gait              adaptive-frequency oscillator for online gait-phase / cadence
goniometry        clinical joint flexion from pose landmarks, with a noise floor
retarget          markerless pose -> humanoid joint targets (mirror teleop)
normative_gait    normative sagittal gait curves (Perry/Winter), cited
pose_landmarks    MediaPipe-style landmark conventions and torso frame
models.h1         approximate Unitree H1-class joint limits and arm chain
"""

__version__ = "0.1.0"

from . import (  # noqa: F401
    linalg,
    imu_ekf,
    pose_imu_fusion,
    kinematics,
    gait,
    goniometry,
    retarget,
    normative_gait,
    pose_landmarks,
)

__all__ = [
    "linalg",
    "imu_ekf",
    "pose_imu_fusion",
    "kinematics",
    "gait",
    "goniometry",
    "retarget",
    "normative_gait",
    "pose_landmarks",
    "__version__",
]
