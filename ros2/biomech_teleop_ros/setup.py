from setuptools import setup
import os
from glob import glob

package_name = "biomech_teleop_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Jaron Mohammed",
    maintainer_email="jim4226@miami.edu",
    description="ROS 2 nodes for biomechanics-grounded humanoid teleoperation.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "pose_source = biomech_teleop_ros.pose_source_node:main",
            "imu_estimator = biomech_teleop_ros.imu_estimator_node:main",
            "joint_fusion = biomech_teleop_ros.joint_fusion_node:main",
            "gait = biomech_teleop_ros.gait_node:main",
            "retarget = biomech_teleop_ros.retarget_node:main",
        ],
    },
)
