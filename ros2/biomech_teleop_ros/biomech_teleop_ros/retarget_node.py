"""Humanoid command / limit-enforcement node.

Takes fused human joint angles and produces H1 joint commands, clamped to the
robot's joint limits so nothing downstream can command an out-of-range pose.
(The full markerless-landmark -> H1 retargeting lives in
``biomech_teleop.retarget.retarget_to_h1``; this node is the joint-space command
stage of that pipeline.)

    sub   ~/fused_joints      sensor_msgs/JointState   (human joint angles)
    pub   ~/h1_joint_commands sensor_msgs/JointState   (limit-clamped)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from . import _ensure_core_importable  # noqa: F401
from biomech_teleop.models.h1 import clamp_to_limits, H1_JOINT_LIMITS


class RetargetNode(Node):
    def __init__(self):
        super().__init__("retarget")
        self.create_subscription(JointState, "fused_joints", self.on_joints, 50)
        self.pub = self.create_publisher(JointState, "h1_joint_commands", 10)
        self.get_logger().info(
            "retarget up: clamping to H1 limits for %d known joints" % len(H1_JOINT_LIMITS))

    def on_joints(self, msg: JointState):
        commanded = clamp_to_limits(dict(zip(msg.name, msg.position)))
        out = JointState()
        out.header.stamp = self.get_clock().now().to_msg()
        out.name = list(commanded.keys())
        out.position = [commanded[n] for n in out.name]
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = RetargetNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
