"""IMU orientation estimator node.

Subscribes a `sensor_msgs/Imu` stream, runs the quaternion MEKF from the core
library, and publishes the filtered orientation and the estimated gyro bias.

    sub   ~/imu            sensor_msgs/Imu           (gyro + accel)
    pub   ~/orientation    geometry_msgs/QuaternionStamped
    pub   ~/gyro_bias      geometry_msgs/Vector3Stamped
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from geometry_msgs.msg import QuaternionStamped, Vector3Stamped

from . import _ensure_core_importable  # noqa: F401  (import triggers path shim)
from biomech_teleop.imu_ekf import ImuEkf


class ImuEstimatorNode(Node):
    def __init__(self):
        super().__init__("imu_estimator")
        self.declare_parameter("gyro_noise", 0.02)
        self.declare_parameter("gyro_bias_noise", 1e-4)
        self.declare_parameter("accel_noise", 0.4)
        self.ekf = ImuEkf(
            gyro_noise=self.get_parameter("gyro_noise").value,
            gyro_bias_noise=self.get_parameter("gyro_bias_noise").value,
            accel_noise=self.get_parameter("accel_noise").value,
        )
        self._last_t = None
        self._initialized = False
        self.sub = self.create_subscription(Imu, "imu", self.on_imu, 50)
        self.pub_q = self.create_publisher(QuaternionStamped, "orientation", 10)
        self.pub_b = self.create_publisher(Vector3Stamped, "gyro_bias", 10)
        self.get_logger().info("imu_estimator up: subscribing 'imu', publishing 'orientation'")

    def on_imu(self, msg: Imu):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        accel = (msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z)
        gyro = (msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z)

        if not self._initialized:
            self.ekf.init_from_accel(accel)
            self._initialized = True
            self._last_t = t
            return

        dt = t - self._last_t
        self._last_t = t
        if dt <= 0.0:
            return
        self.ekf.predict(gyro, dt)
        self.ekf.update_accel(accel)

        q = self.ekf.orientation
        qmsg = QuaternionStamped()
        qmsg.header = msg.header
        qmsg.quaternion.w, qmsg.quaternion.x, qmsg.quaternion.y, qmsg.quaternion.z = q
        self.pub_q.publish(qmsg)

        b = self.ekf.bias
        bmsg = Vector3Stamped()
        bmsg.header = msg.header
        bmsg.vector.x, bmsg.vector.y, bmsg.vector.z = b
        self.pub_b.publish(bmsg)


def main(args=None):
    rclpy.init(args=args)
    node = ImuEstimatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
