"""Gait-phase estimator node.

Reads one scalar joint angle out of a fused JointState stream and runs the
adaptive-frequency oscillator to publish live gait-cycle phase and cadence.

    sub   ~/fused_joints   sensor_msgs/JointState
    pub   ~/gait           std_msgs/Float64MultiArray  [phase, cadence_spm, freq_hz]
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from . import _ensure_core_importable  # noqa: F401
from biomech_teleop.gait import GaitPhaseEstimator


class GaitNode(Node):
    def __init__(self):
        super().__init__("gait")
        self.declare_parameter("joint_name", "knee")
        self.declare_parameter("freq_hz0", 0.9)
        self.joint_name = self.get_parameter("joint_name").value
        self.est = GaitPhaseEstimator(freq_hz0=self.get_parameter("freq_hz0").value)
        self._last_t = None
        self.create_subscription(JointState, "fused_joints", self.on_joints, 50)
        self.pub = self.create_publisher(Float64MultiArray, "gait", 10)

    def on_joints(self, msg: JointState):
        if self.joint_name not in msg.name:
            return
        value = msg.position[msg.name.index(self.joint_name)]
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self._last_t is None:
            self._last_t = t
            return
        dt = t - self._last_t
        self._last_t = t
        if dt <= 0.0:
            return
        self.est.update(value, dt)
        out = Float64MultiArray()
        out.data = [self.est.phase, self.est.cadence_spm, self.est.frequency_hz]
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = GaitNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
