"""Drives the wbc_node through the table scenario using only ROS topics
(what an upstream task planner / behaviour tree would do).

    ros2 run humanoid_loco_manip_ros scripted_mission
"""
from __future__ import annotations

import rclpy
from geometry_msgs.msg import PointStamped, Twist, Vector3
from rclpy.node import Node


class Mission(Node):
    # (time [s], action, args)
    PLAN = [
        (1.0, "cmd", (0.35, 0.0)),
        (3.5, "push", (0.0, 0.25)),
        (6.5, "cmd", (0.0, 0.0)),
        (9.5, "hand", (1.85, -0.10, 0.85)),
        (12.0, "hand", (1.80, -0.15, 1.10)),
        (15.0, "done", ()),
    ]

    def __init__(self):
        super().__init__("hlm_mission")
        self.cmd = self.create_publisher(Twist, "cmd_vel", 10)
        self.push = self.create_publisher(Vector3, "push", 10)
        self.hand = self.create_publisher(PointStamped, "hand_target", 10)
        self.t0 = self.get_clock().now()
        self.i = 0
        self.create_timer(0.05, self.tick)

    def tick(self):
        t = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        while self.i < len(self.PLAN) and t >= self.PLAN[self.i][0]:
            _, act, a = self.PLAN[self.i]
            self.get_logger().info(f"t={t:5.2f}s  {act} {a}")
            if act == "cmd":
                m = Twist()
                m.linear.x, m.linear.y = a
                self.cmd.publish(m)
            elif act == "push":
                self.push.publish(Vector3(x=a[0], y=a[1], z=0.0))
            elif act == "hand":
                m = PointStamped()
                m.header.frame_id = "world"
                m.point.x, m.point.y, m.point.z = a
                self.hand.publish(m)
            elif act == "done":
                raise SystemExit
            self.i += 1


def main():
    rclpy.init()
    n = Mission()
    try:
        rclpy.spin(n)
    except SystemExit:
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
