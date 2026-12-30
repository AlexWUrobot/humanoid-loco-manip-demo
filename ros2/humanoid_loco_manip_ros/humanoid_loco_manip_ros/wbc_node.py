"""ROS 2 node running the full loco-manipulation stack at a fixed rate.

Subscribes
    /cmd_vel        geometry_msgs/Twist        linear.x / linear.y walking velocity
    /hand_target    geometry_msgs/PointStamped right-hand target in `world`
    /hand_release   std_msgs/Empty             drop the hand task (posture takes over)
    /push           geometry_msgs/Vector3      CoM velocity impulse (x, y) for testing
Publishes
    /joint_states   sensor_msgs/JointState     22 joints (robot_state_publisher -> TF)
    TF world -> base_link                      floating base (pelvis)
    /footsteps      visualization_msgs/MarkerArray  footsteps, CoM, support foot
    /diagnostics    diagnostic_msgs/DiagnosticArray planner mode, WBC solve time, loop jitter
Parameters
    rate_hz (200), controller ('policy' | 'dcm'), policy_path ('' = bundled)
"""
from __future__ import annotations

import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PointStamped, TransformStamped, Twist, Vector3
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from ._hlm_path import ensure_hlm

ensure_hlm()
from hlm.stack import LocoManipStack, make_controller  # noqa: E402


def rot_to_quat(R):
    w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return ((R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w)


class WBCNode(Node):
    def __init__(self):
        super().__init__("hlm_wbc")
        self.declare_parameter("rate_hz", 200.0)
        self.declare_parameter("controller", "policy")
        self.declare_parameter("policy_path", "")
        rate = float(self.get_parameter("rate_hz").value)
        kind = str(self.get_parameter("controller").value)
        ppath = str(self.get_parameter("policy_path").value) or None
        self.stack = LocoManipStack(make_controller(kind, ppath), dt=1.0 / rate)
        self.names = self.stack.robot.names

        self.pub_js = self.create_publisher(JointState, "joint_states", 10)
        self.pub_mk = self.create_publisher(MarkerArray, "footsteps", 10)
        self.pub_diag = self.create_publisher(DiagnosticArray, "diagnostics", 10)
        self.tf = TransformBroadcaster(self)
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd, qos)
        self.create_subscription(PointStamped, "hand_target", self.on_hand, qos)
        self.create_subscription(Empty, "hand_release", lambda _: self.stack.set_hand_target("r", None), qos)
        self.create_subscription(Vector3, "push", lambda m: self.stack.push([m.x, m.y]), qos)

        self.period = 1.0 / rate
        self.timer = self.create_timer(self.period, self.tick)
        self.last_wall = None
        self.jitter = []
        self.ticks = 0
        self.get_logger().info(f"hlm WBC running at {rate:.0f} Hz with '{kind}' footstep controller")

    # ------------------------------------------------------------------ callbacks
    def on_cmd(self, m: Twist):
        vx = float(np.clip(m.linear.x, -0.2, 0.7))
        vy = float(np.clip(m.linear.y, -0.1, 0.1))
        self.stack.set_cmd(vx, vy)

    def on_hand(self, m: PointStamped):
        self.stack.set_hand_target("r", [m.point.x, m.point.y, m.point.z], duration=1.5)

    # ------------------------------------------------------------------ loop
    def tick(self):
        now = time.perf_counter()
        if self.last_wall is not None:
            self.jitter.append(abs((now - self.last_wall) - self.period) * 1e6)
        self.last_wall = now
        o = self.stack.step()
        stamp = self.get_clock().now().to_msg()

        js = JointState()
        js.header.stamp = stamp
        js.name = self.names
        js.position = o["q"].tolist()
        self.pub_js.publish(js)

        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = "world"
        tf.child_frame_id = "base_link"
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = o["base_pos"].tolist()
        q = rot_to_quat(o["base_R"])
        tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = q
        self.tf.sendTransform(tf)

        self.ticks += 1
        if self.ticks % 10 == 0:
            self.publish_markers(o, stamp)
        if self.ticks % 100 == 0:
            self.publish_diag(o)

    def publish_markers(self, o, stamp):
        arr = MarkerArray()
        log = [e for e in self.stack.planner.log if e[1] in "lr"][-12:]
        for i, (_, side, xy) in enumerate(log):
            m = Marker()
            m.header.frame_id, m.header.stamp = "world", stamp
            m.ns, m.id, m.type, m.action = "footsteps", i, Marker.CUBE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(xy[0]) + 0.04, float(xy[1]), 0.002
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = 0.22, 0.10, 0.004
            m.color.r, m.color.g, m.color.b, m.color.a = (0.46, 0.73, 0.0, 0.6) if side == "l" else (0.3, 0.5, 0.7, 0.6)
            arr.markers.append(m)
        c = Marker()
        c.header.frame_id, c.header.stamp = "world", stamp
        c.ns, c.id, c.type, c.action = "com", 0, Marker.SPHERE, Marker.ADD
        c.pose.position.x, c.pose.position.y, c.pose.position.z = o["com"].tolist()
        c.pose.orientation.w = 1.0
        c.scale.x = c.scale.y = c.scale.z = 0.05
        c.color.r, c.color.g, c.color.b, c.color.a = 0.2, 0.4, 0.9, 1.0
        arr.markers.append(c)
        self.pub_mk.publish(arr)

    def publish_diag(self, o):
        j = np.array(self.jitter[-200:]) if self.jitter else np.zeros(1)
        st = DiagnosticStatus(name="hlm_wbc", hardware_id="sim")
        st.level = DiagnosticStatus.ERROR if o["mode"] == "fallen" else DiagnosticStatus.OK
        st.message = o["mode"]
        st.values = [KeyValue(key="wbc_solve_us", value=f"{o['solve_us']:.0f}"),
                     KeyValue(key="com_err_mm", value=f"{1e3 * np.linalg.norm(o['com'] - o['com_ref']):.2f}"),
                     KeyValue(key="loop_jitter_p99_us", value=f"{np.percentile(j, 99):.0f}"),
                     KeyValue(key="joints_at_limit", value=str(o["locked"])),
                     KeyValue(key="footsteps", value=str(len(self.stack.planner.log)))]
        d = DiagnosticArray()
        d.header.stamp = self.get_clock().now().to_msg()
        d.status = [st]
        self.pub_diag.publish(d)


def main():
    rclpy.init()
    node = WBCNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
