from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    map_dir = Path.home() / 'ros2_ws/maps/os1_20261129_190114'
    live = LaunchConfiguration('live')
    can_arguments = {'interface': LaunchConfiguration('can_interface')}
    socketcan_launch = [FindPackageShare('ros2_socketcan'), 'launch']
    route_parameters = {'map_path': ParameterValue(LaunchConfiguration('map_path'), value_type=str), 'route_path': ParameterValue(LaunchConfiguration('route_path'), value_type=str)}
    return LaunchDescription([DeclareLaunchArgument('map_path', default_value=str(map_dir / 'map.ply')), DeclareLaunchArgument('route_path', default_value=str(map_dir / 'patrol.json')), DeclareLaunchArgument('live', default_value='false'), DeclareLaunchArgument('start_can', default_value='true'), DeclareLaunchArgument('can_interface', default_value='can1'), DeclareLaunchArgument('linear_speed', default_value='0.15'), DeclareLaunchArgument('max_yaw_rate', default_value='0.35'), GroupAction(condition=IfCondition(LaunchConfiguration('start_can')), actions=[IncludeLaunchDescription(AnyLaunchDescriptionSource(PathJoinSubstitution([*socketcan_launch, 'socket_can_receiver.launch.py'])), launch_arguments=can_arguments.items(), condition=UnlessCondition(live)), GroupAction(condition=IfCondition(live), actions=[IncludeLaunchDescription(AnyLaunchDescriptionSource(PathJoinSubstitution([*socketcan_launch, 'socket_can_bridge.launch.xml'])), launch_arguments=can_arguments.items()), Node(package='kitech_can', executable='kitech_can', parameters=[{'transmit_enabled': True, 'require_rf_auto': True}], output='screen')])]), Node(package='kitech_patrol', executable='patrol', parameters=[{**route_parameters, 'live': ParameterValue(live, value_type=bool), 'linear_speed': ParameterValue(LaunchConfiguration('linear_speed'), value_type=float), 'max_yaw_rate': ParameterValue(LaunchConfiguration('max_yaw_rate'), value_type=float)}], output='screen'), Node(package='kitech_patrol', executable='patrol_rviz', parameters=[route_parameters], output='screen')])
