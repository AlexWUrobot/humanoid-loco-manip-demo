"""wbc_node + robot_state_publisher (URDF generated from the Python model) [+ RViz].

    export HLM_ROOT=/path/to/humanoid-loco-manip-demo
    ros2 launch humanoid_loco_manip_ros demo.launch.py rviz:=true controller:=policy
"""
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def nodes(context):
    root = os.environ.get("HLM_ROOT", "")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from hlm.robot import Humanoid  # single source of truth for the robot description
    urdf = Humanoid().to_urdf()
    env = {"HLM_ROOT": root}
    share = get_package_share_directory("humanoid_loco_manip_ros")
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        Node(package="humanoid_loco_manip_ros", executable="wbc_node", output="screen",
             additional_env=env,
             parameters=[{"controller": LaunchConfiguration("controller").perform(context),
                          "rate_hz": float(LaunchConfiguration("rate_hz").perform(context))}]),
        Node(package="rviz2", executable="rviz2", arguments=["-d", os.path.join(share, "rviz", "demo.rviz")],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("controller", default_value="policy", description="policy | dcm"),
        DeclareLaunchArgument("rate_hz", default_value="200"),
        DeclareLaunchArgument("rviz", default_value="false"),
        OpaqueFunction(function=nodes),
    ])
