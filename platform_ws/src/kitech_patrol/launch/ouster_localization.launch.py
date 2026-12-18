from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    map_path = Path.home() / 'ros2_ws/maps/os1_20261129_190114/map.ply'
    return LaunchDescription([DeclareLaunchArgument('map_path', default_value=str(map_path)), DeclareLaunchArgument('start_ouster', default_value='true'), DeclareLaunchArgument('start_rviz', default_value='true'), IncludeLaunchDescription(PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare('kitech_localization_bringup'), 'launch', 'ouster_localization.launch.py'])), launch_arguments={'map_path': LaunchConfiguration('map_path'), 'start_ouster': LaunchConfiguration('start_ouster')}.items()), Node(package='rviz2', executable='rviz2', arguments=['-d', PathJoinSubstitution([FindPackageShare('kitech_patrol'), 'config', 'patrol.rviz'])], condition=IfCondition(LaunchConfiguration('start_rviz')))])
