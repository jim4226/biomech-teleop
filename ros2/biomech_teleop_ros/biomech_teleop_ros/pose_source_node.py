"""Synthetic source node - drives the whole graph with no hardware.

Replays a deterministic walking sequence (normative gait + noise) and publishes
the three inputs the pipeline consumes, so `ros2 launch ... teleop_offline` runs
end to end on any machine. This is SYNTHETIC data, not a sensor feed.

    pub   ~/imu             sensor_msgs/Imu          (thigh IMU: gyro + accel)
    pub   ~/pose_joints     sensor_msgs/JointState   (knee angle, low rate, noisy)
    pub   ~/imu_joint_rates sensor_msgs/JointState   (knee rate, high rate)
"""

import math
import random

import rclpy
from rclpy.node import Node
from builtin_interfaces.msg import Time
from sensor_msgs.msg import Imu, JointState

from . import _ensure_core_importable  # noqa: F401
from biomech_teleop import linalg as la
from biomech_teleop import normative_gait as ng

G = 9.81


class PoseSourceNode(Node):
    def __init__(self):
        super().__init__("pose_source")
        self.declare_parameter("stride_hz", 0.95)
        self.declare_parameter("imu_rate", 200.0)
        self.declare_parameter("pose_rate", 30.0)
        self.stride_hz = self.get_parameter("stride_hz").value
        self.imu_rate = self.get_parameter("imu_rate").value
        self.pose_every = max(1, round(self.imu_rate / self.get_parameter("pose_rate").value))
        self.bias = (0.03, -0.02, 0.015)
        self.rng = random.Random(20260722)

        self.pub_imu = self.create_publisher(Imu, "imu", 50)
        self.pub_pose = self.create_publisher(JointState, "pose_joints", 20)
        self.pub_rate = self.create_publisher(JointState, "imu_joint_rates", 50)

        self.i = 0
        self.dt = 1.0 / self.imu_rate
        self.timer = self.create_timer(self.dt, self.tick)

    def _stamp(self, t: float) -> Time:
        msg = Time()
        msg.sec = int(t)
        msg.nanosec = int((t - int(t)) * 1e9)
        return msg

    def _phase(self, t):
        return (self.stride_hz * t) % 1.0

    def tick(self):
        t = self.i * self.dt
        stamp = self._stamp(t)

        thigh_pitch = lambda tt: math.radians(ng.sample("hip", self._phase(tt)))  # noqa: E731
        knee = lambda tt: math.radians(ng.sample("knee", self._phase(tt)))         # noqa: E731

        q = la.q_from_axis_angle((0.0, 1.0, 0.0), thigh_pitch(t))
        w = (thigh_pitch(t + 1e-4) - thigh_pitch(t - 1e-4)) / 2e-4
        a_body = la.q_rotate(la.q_conj(q), (0.0, 0.0, G))

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "thigh"
        imu.angular_velocity.x = self.bias[0] + self.rng.gauss(0, 0.02)
        imu.angular_velocity.y = w + self.bias[1] + self.rng.gauss(0, 0.02)
        imu.angular_velocity.z = self.bias[2] + self.rng.gauss(0, 0.02)
        imu.linear_acceleration.x = a_body[0] + self.rng.gauss(0, 0.25)
        imu.linear_acceleration.y = a_body[1] + self.rng.gauss(0, 0.25)
        imu.linear_acceleration.z = a_body[2] + self.rng.gauss(0, 0.25)
        self.pub_imu.publish(imu)

        rate = JointState()
        rate.header.stamp = stamp
        rate.name = ["knee"]
        knee_rate = (knee(t + 1e-4) - knee(t - 1e-4)) / 2e-4
        rate.velocity = [knee_rate + self.rng.gauss(0, 0.05)]
        self.pub_rate.publish(rate)

        if self.i % self.pose_every == 0:
            pose = JointState()
            pose.header.stamp = stamp
            pose.name = ["knee"]
            pose.position = [knee(t) + math.radians(self.rng.gauss(0, 3.0))]
            self.pub_pose.publish(pose)

        self.i += 1


def main(args=None):
    rclpy.init(args=args)
    node = PoseSourceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
