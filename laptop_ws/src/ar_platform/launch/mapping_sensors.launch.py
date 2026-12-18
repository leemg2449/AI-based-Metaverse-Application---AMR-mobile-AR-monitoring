import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource, PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from ar_platform.launch_utils import static_tf_args

def _static_tf(context):
    ext = LaunchConfiguration('extrinsics').perform(context)
    return [Node(package='tf2_ros', executable='static_transform_publisher', name='base_to_os_sensor', arguments=static_tf_args(ext, 'T_base_lidar', 'base_link', 'os_sensor'))]

def generate_launch_description():
    share = get_package_share_directory('ar_platform')
    ouster_launch = os.path.join(get_package_share_directory('ouster_ros'), 'launch', 'sensor.launch.xml')
    args = [DeclareLaunchArgument('sensor_hostname', default_value='os-122636002429.local'), DeclareLaunchArgument('udp_dest', default_value=''), DeclareLaunchArgument('with_ouster', default_value='true'), DeclareLaunchArgument('with_crop', default_value='true'), DeclareLaunchArgument('crop_padding_m', default_value='0.15'), DeclareLaunchArgument('ouster_reliable', default_value='false'), DeclareLaunchArgument('camera_serial', default_value='_233622073053'), DeclareLaunchArgument('lidar_mode', default_value='1024x10'), DeclareLaunchArgument('timestamp_mode', default_value='TIME_FROM_ROS_TIME'), DeclareLaunchArgument('with_camera', default_value='true'), DeclareLaunchArgument('camera_profile', default_value='848x480x15'), DeclareLaunchArgument('extrinsics', default_value=os.path.join(share, 'config', 'extrinsics.yaml'))]
    ouster = IncludeLaunchDescription(AnyLaunchDescriptionSource(ouster_launch), launch_arguments={'sensor_hostname': LaunchConfiguration('sensor_hostname'), 'lidar_mode': LaunchConfiguration('lidar_mode'), 'timestamp_mode': LaunchConfiguration('timestamp_mode'), 'udp_dest': LaunchConfiguration('udp_dest'), 'point_cloud_frame': 'os_sensor', 'proc_mask': 'PCL|IMU', 'point_type': 'original', 'use_system_default_qos': LaunchConfiguration('ouster_reliable'), 'viz': 'false'}.items(), condition=IfCondition(LaunchConfiguration('with_ouster')))
    realsense = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')), launch_arguments={'camera_namespace': 'camera', 'camera_name': 'camera', 'serial_no': LaunchConfiguration('camera_serial'), 'enable_color': 'true', 'enable_depth': 'true', 'enable_infra1': 'false', 'enable_infra2': 'false', 'enable_gyro': 'false', 'enable_accel': 'false', 'rgb_camera.color_profile': LaunchConfiguration('camera_profile'), 'depth_module.depth_profile': LaunchConfiguration('camera_profile'), 'align_depth.enable': 'true', 'enable_sync': 'true'}.items(), condition=IfCondition(LaunchConfiguration('with_camera')))
    crop = Node(package='amr_mapping', executable='platform_cloud_filter', output='screen', remappings=[('input_points', '/ouster/points'), ('filtered_points', '/mapping/points')], parameters=[{'padding_m': ParameterValue(LaunchConfiguration('crop_padding_m'), value_type=float)}], condition=IfCondition(LaunchConfiguration('with_crop')))
    return LaunchDescription(args + [ouster, realsense, OpaqueFunction(function=_static_tf), crop])
