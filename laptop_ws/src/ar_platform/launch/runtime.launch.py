import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from ar_platform.launch_utils import static_tf_args

def _nodes(context):
    share = get_package_share_directory('ar_platform')
    ext = os.path.expanduser(LaunchConfiguration('extrinsics').perform(context))
    map_npy = os.path.expanduser(LaunchConfiguration('map_npy').perform(context))
    path_csv = os.path.expanduser(LaunchConfiguration('path_csv').perform(context))
    params = os.path.join(share, 'config', 'platform.yaml')
    nodes = [Node(package='tf2_ros', executable='static_transform_publisher', name='base_to_os_sensor', arguments=static_tf_args(ext, 'T_base_lidar', 'base_link', 'os_sensor')), Node(package='ar_platform', executable='map_localizer', name='map_localizer', output='screen', parameters=[params, {'map_npy': map_npy, 'extrinsics_yaml': ext}]), Node(package='ar_platform', executable='ar_bridge', name='ar_bridge', output='screen', parameters=[params])]
    if path_csv:
        nodes.append(Node(package='ar_platform', executable='path_publisher', name='path_publisher', output='screen', parameters=[{'csv_path': path_csv, 'topic': '/plan'}]))
    return nodes

def generate_launch_description():
    share = get_package_share_directory('ar_platform')
    ouster_launch = os.path.join(get_package_share_directory('ouster_ros'), 'launch', 'sensor.launch.xml')
    args = [DeclareLaunchArgument('sensor_hostname', default_value=''), DeclareLaunchArgument('lidar_mode', default_value='1024x10'), DeclareLaunchArgument('timestamp_mode', default_value='TIME_FROM_ROS_TIME'), DeclareLaunchArgument('use_ouster', default_value='true'), DeclareLaunchArgument('extrinsics', default_value=os.path.join(share, 'config', 'extrinsics.yaml')), DeclareLaunchArgument('map_npy', default_value='~/amr_ar_ws/data/map/map_points.npy'), DeclareLaunchArgument('path_csv', default_value=''), DeclareLaunchArgument('rviz', default_value='false')]
    ouster = IncludeLaunchDescription(AnyLaunchDescriptionSource(ouster_launch), launch_arguments={'sensor_hostname': LaunchConfiguration('sensor_hostname'), 'lidar_mode': LaunchConfiguration('lidar_mode'), 'timestamp_mode': LaunchConfiguration('timestamp_mode'), 'point_cloud_frame': 'os_sensor', 'viz': 'false'}.items(), condition=IfCondition(LaunchConfiguration('use_ouster')))
    rviz = Node(package='rviz2', executable='rviz2', name='rviz2', arguments=['-d', os.path.join(share, 'config', 'platform.rviz')], condition=IfCondition(LaunchConfiguration('rviz')))
    return LaunchDescription(args + [ouster, OpaqueFunction(function=_nodes), rviz])
