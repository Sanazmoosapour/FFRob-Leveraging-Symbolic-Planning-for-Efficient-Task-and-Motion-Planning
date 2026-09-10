#!/usr/bin/env python3
"""
Full simulation bringup for the FFRob TAMP demo.

Starts, in one shot:
  * Gazebo with worlds/tamp_world.world (two tables + red cube)
  * robot_state_publisher with the TurtleBot3 Waffle Pi + OpenManipulator-X
    description
  * ros2_control: joint_state_broadcaster, diff_drive_controller,
    arm_controller (FollowJointTrajectory), gripper_controller
    (GripperCommand)
  * the robot spawned at the origin facing +x

This delegates to the upstream ``turtlebot3_manipulation_gazebo`` launch
file, which already wires the controllers correctly -- the previous
``launch_sim.launch.py`` started only gzserver/gzclient, so no robot,
no controllers and no ``/gazebo/set_entity_state`` ever appeared.

Usage:
    ros2 launch launch/tamp_sim.launch.py
    ros2 launch launch/tamp_sim.launch.py use_moveit:=true start_rviz:=true
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    # Resolve the world relative to this file so the launch works no
    # matter what the current working directory is.
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_world = os.path.join(repo_root, 'worlds', 'tamp_world.world')

    tb3_gazebo_launch = os.path.join(
        get_package_share_directory('turtlebot3_manipulation_gazebo'),
        'launch', 'gazebo.launch.py')
    moveit_launch = os.path.join(
        get_package_share_directory('turtlebot3_manipulation_moveit_config'),
        'launch', 'move_group.launch.py')

    world = LaunchConfiguration('world')
    use_moveit = LaunchConfiguration('use_moveit')
    start_rviz = LaunchConfiguration('start_rviz')

    return LaunchDescription([
        DeclareLaunchArgument(
            'world', default_value=default_world,
            description='Gazebo world file'),
        DeclareLaunchArgument(
            'use_moveit', default_value='false',
            description='Also start move_group. Not needed: the bridge '
                        'computes IK itself and drives arm_controller '
                        'directly via FollowJointTrajectory.'),
        DeclareLaunchArgument(
            'start_rviz', default_value='false',
            description='Start RViz'),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(tb3_gazebo_launch),
            launch_arguments={
                'world': world,
                'start_rviz': start_rviz,
                # Spawn at the origin, facing table A.
                'x_pose': '0.0',
                'y_pose': '0.0',
                'z_pose': '0.01',
                'yaw': '0.0',
            }.items(),
        ),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(moveit_launch),
            launch_arguments={'use_sim': 'true'}.items(),
            condition=IfCondition(use_moveit),
        ),
    ])
