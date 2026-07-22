"""Offline end-to-end graph: synthetic source -> estimators -> H1 commands.

Runs with no hardware:

    colcon build --packages-select biomech_teleop_ros
    source install/setup.bash
    ros2 launch biomech_teleop_ros teleop_offline.launch.py

Then inspect:
    ros2 topic echo /gait                 # [phase, cadence_spm, freq_hz]
    ros2 topic echo /h1/joint_commands
    ros2 topic echo /imu/orientation
"""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="biomech_teleop_ros", executable="pose_source", name="pose_source",
            remappings=[("imu", "/imu/data"),
                        ("pose_joints", "/pose/joint_states"),
                        ("imu_joint_rates", "/imu/joint_rates")],
        ),
        Node(
            package="biomech_teleop_ros", executable="imu_estimator", name="imu_estimator",
            remappings=[("imu", "/imu/data"),
                        ("orientation", "/imu/orientation"),
                        ("gyro_bias", "/imu/gyro_bias")],
        ),
        Node(
            package="biomech_teleop_ros", executable="joint_fusion", name="joint_fusion",
            parameters=[{"joints": ["knee"]}],
            remappings=[("pose_joints", "/pose/joint_states"),
                        ("imu_joint_rates", "/imu/joint_rates"),
                        ("fused_joints", "/fused/joint_states")],
        ),
        Node(
            package="biomech_teleop_ros", executable="gait", name="gait",
            parameters=[{"joint_name": "knee"}],
            remappings=[("fused_joints", "/fused/joint_states"),
                        ("gait", "/gait")],
        ),
        Node(
            package="biomech_teleop_ros", executable="retarget", name="retarget",
            remappings=[("fused_joints", "/fused/joint_states"),
                        ("h1_joint_commands", "/h1/joint_commands")],
        ),
    ])
