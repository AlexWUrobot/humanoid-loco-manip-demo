from glob import glob

from setuptools import setup

package_name = "humanoid_loco_manip_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="ROS 2 wrapper for the humanoid loco-manipulation stack",
    license="MIT",
    entry_points={
        "console_scripts": [
            "wbc_node = humanoid_loco_manip_ros.wbc_node:main",
            "scripted_mission = humanoid_loco_manip_ros.scripted_mission:main",
        ],
    },
)
