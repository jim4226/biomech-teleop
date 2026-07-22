"""Pose + IMU joint-angle fusion node.

Fuses a low-rate, noisy pose-derived joint angle with a high-rate IMU-derived
joint rate into a smooth, drift-free angle track (per-joint Kalman filter).

    sub   ~/pose_joints      sensor_msgs/JointState   (position, low rate)
    sub   ~/imu_joint_rates  sensor_msgs/JointState   (velocity, high rate)
    pub   ~/fused_joints     sensor_msgs/JointState   (position + velocity)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from . import _ensure_core_importable  # noqa: F401
from biomech_teleop.pose_imu_fusion import MultiJointFusion


class JointFusionNode(Node):
    def __init__(self):
        super().__init__("joint_fusion")
        self.declare_parameter("joints", ["knee"])
        self.declare_parameter("accel_noise", 60.0)
        self.declare_parameter("pose_noise", 0.05)
        self.declare_parameter("rate_noise", 0.05)
        self.declare_parameter("publish_rate_hz", 100.0)

        names = list(self.get_parameter("joints").value)
        self.fusion = MultiJointFusion(names, accel_noise=self.get_parameter("accel_noise").value)
        self.pose_noise = self.get_parameter("pose_noise").value
        self.rate_noise = self.get_parameter("rate_noise").value
        self._last_t = None

        self.create_subscription(JointState, "imu_joint_rates", self.on_rates, 50)
        self.create_subscription(JointState, "pose_joints", self.on_pose, 20)
        self.pub = self.create_publisher(JointState, "fused_joints", 10)
        hz = self.get_parameter("publish_rate_hz").value
        self.timer = self.create_timer(1.0 / hz, self.publish_fused)

    def on_rates(self, msg: JointState):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self._last_t is not None:
            dt = t - self._last_t
            if dt > 0.0:
                self.fusion.predict(dt)
        self._last_t = t
        if msg.velocity:
            self.fusion.update_rates(dict(zip(msg.name, msg.velocity)), noise=self.rate_noise)

    def on_pose(self, msg: JointState):
        if msg.position:
            self.fusion.update_angles(dict(zip(msg.name, msg.position)), noise=self.pose_noise)

    def publish_fused(self):
        angles = self.fusion.angles()
        rates = self.fusion.rates()
        out = JointState()
        out.header.stamp = self.get_clock().now().to_msg()
        out.name = list(angles.keys())
        out.position = [angles[n] for n in out.name]
        out.velocity = [rates[n] for n in out.name]
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = JointFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
