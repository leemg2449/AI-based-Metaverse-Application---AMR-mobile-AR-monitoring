import math
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.logging import get_logger
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

ARGUMENTS = {'verbose': 'false', 'start_ouster': 'true', 'ouster_params': PathJoinSubstitution([FindPackageShare('ouster_ros'), 'config', 'driver_params.yaml']), 'localization_params': PathJoinSubstitution([FindPackageShare('lidar_localization_ros2'), 'param', 'localization.yaml']), 'map_path': '/home/kitech/ros2_ws/maps/os1_20261121_164548/261121_map.ply', 'cloud_topic': '/ouster/points', 'imu_topic': '/ouster/imu', 'map_frame': 'map', 'base_frame': 'base_link', 'lidar_frame': 'os_lidar', 'sensor_frame': 'os_sensor', 'publish_sensor_tf': 'true', 'sensor_x': '0.30', 'sensor_y': '-0.24', 'sensor_z': '0.0', 'sensor_roll': '0.0', 'sensor_pitch': '0.0', 'sensor_yaw': '0.0', 'initial_x': '', 'initial_y': '', 'initial_z': '', 'initial_yaw': str(math.pi), 'utm_epsg': '0', 'utm_origin_x': '', 'utm_origin_y': '', 'map_to_utm_yaw': '0.0', 'use_imu_preintegration': 'false', 'use_continuous_time_deskew': 'false', 'use_sim_time': 'false'}

def monitor_exit(action, name, allow_success=False):
    def on_exit(event, context):
        if context.is_shutdown or (allow_success and event.returncode == 0):
            return []
        reason = f'Required node {name} exited (code {event.returncode}). See ROS launch logs.'
        get_logger("kitech_bringup").warning(reason)
        return [EmitEvent(event=Shutdown(reason=reason))]

    return RegisterEventHandler(OnProcessExit(target_action=action, on_exit=on_exit))

def setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    def number(name):
        result = float(value(name))
        if not math.isfinite(result):
            raise ValueError(f'{name} must be finite')
        return result

    map_path = Path(value('map_path')).expanduser().resolve()
    if not map_path.is_file():
        raise ValueError(f'Map file does not exist: {map_path}')
    initial_yaw = number('initial_yaw')
    sensor_x, sensor_y, sensor_z = (number(name) for name in ('sensor_x', 'sensor_y', 'sensor_z'))
    c, s = math.cos(initial_yaw), math.sin(initial_yaw)
    default_center = {'initial_x': -c * sensor_x + s * sensor_y, 'initial_y': -s * sensor_x - c * sensor_y, 'initial_z': -sensor_z}
    initial_center = {name: number(name) if value(name) else default for name, default in default_center.items()}
    use_sim_time = IfCondition(LaunchConfiguration('use_sim_time')).evaluate(context)
    utm_epsg = int(value('utm_epsg'))
    map_frame = value('map_frame')
    base_frame = value('base_frame')
    sensor_frame = value('sensor_frame')
    verbose = IfCondition(LaunchConfiguration('verbose')).evaluate(context)
    output = 'both' if verbose else 'own_log'
    show_position = not verbose and sys.stdout.isatty()
    filtered_cloud = '/kitech/localization/filtered_points'
    nav_params = {'map_frame': map_frame, 'utm_epsg': utm_epsg, 'use_sim_time': use_sim_time, 'show_position': show_position, 'display_cloud_topic': value('cloud_topic'), 'display_filtered_topic': filtered_cloud}
    if utm_epsg:
        if not (32601 <= utm_epsg <= 32660 or 32701 <= utm_epsg <= 32760):
            raise ValueError('utm_epsg must be a WGS84 UTM EPSG code or 0')
        if not value('utm_origin_x') or not value('utm_origin_y'):
            raise ValueError('UTM mode requires utm_origin_x and utm_origin_y')
        nav_params.update({name: number(name) for name in ('utm_origin_x', 'utm_origin_y', 'map_to_utm_yaw')})

    ouster = IncludeLaunchDescription(PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare('ouster_ros'), 'launch', 'driver.launch.py'])), launch_arguments={'params_file': value('ouster_params'), 'viz': 'false', 'driver_output': output, 'shutdown_on_driver_exit': 'true'}.items(), condition=IfCondition(LaunchConfiguration('start_ouster')))
    sensor_tf = Node(package='tf2_ros', executable='static_transform_publisher', name='base_to_ouster', arguments=['--x', value('sensor_x'), '--y', value('sensor_y'), '--z', value('sensor_z'), '--roll', value('sensor_roll'), '--pitch', value('sensor_pitch'), '--yaw', value('sensor_yaw'), '--frame-id', base_frame, '--child-frame-id', sensor_frame], condition=IfCondition(LaunchConfiguration('publish_sensor_tf')), output=output)
    cloud_filter = Node(package='kitech_localization_bringup', executable='platform_cloud_filter', parameters=[{'base_frame': base_frame, 'lidar_frame': value('lidar_frame'), 'use_sim_time': use_sim_time}], remappings=[('input_points', value('cloud_topic')), ('filtered_points', filtered_cloud)], output=output)
    localization = Node(package='lidar_localization_ros2', executable='lidar_localization_node', name='lidar_localization', output=output, parameters=[value('localization_params'), {'use_sim_time': use_sim_time, 'global_frame_id': map_frame, 'base_frame_id': base_frame, 'map_path': str(map_path), 'use_pcd_map': True, 'set_initial_pose': True, 'initial_pose_x': initial_center['initial_x'], 'initial_pose_y': initial_center['initial_y'], 'initial_pose_z': initial_center['initial_z'], 'initial_pose_qx': 0.0, 'initial_pose_qy': 0.0, 'initial_pose_qz': math.sin(initial_yaw / 2.0), 'initial_pose_qw': math.cos(initial_yaw / 2.0), 'use_imu_preintegration': IfCondition(LaunchConfiguration('use_imu_preintegration')).evaluate(context), 'use_continuous_time_deskew': IfCondition(LaunchConfiguration('use_continuous_time_deskew')).evaluate(context), 'imu_preintegration_use_base_frame_transform': True}], remappings=[('/cloud', filtered_cloud), ('/imu', value('imu_topic'))])
    startup = Node(package='lidar_localization_ros2', executable='start_lifecycle_node.py', arguments=['lidar_localization'], output=output)
    nav = Node(package='kitech_localization_bringup', executable='kitech_nav_publisher', parameters=[nav_params], output={'stdout': 'screen', 'stderr': 'own_log'} if show_position else output, **({'output_format': '{line}'} if show_position else {}))
    return [monitor_exit(sensor_tf, 'base_to_ouster'), monitor_exit(cloud_filter, 'platform_cloud_filter'), monitor_exit(nav, 'kitech_nav_publisher'), monitor_exit(localization, 'lidar_localization'), monitor_exit(startup, 'localization_startup', allow_success=True), sensor_tf, cloud_filter, nav, localization, startup, ouster]

def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(name, default_value=default) for name, default in ARGUMENTS.items()] + [OpaqueFunction(function=setup)])
