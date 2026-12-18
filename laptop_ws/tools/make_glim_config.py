#!/usr/bin/env python3
import argparse
from pathlib import Path
import re
import shutil

from ament_index_python.packages import get_package_share_directory
import numpy as np

from bag_utils import iter_msgs, list_topics
import se3

def replace(path, key, value, pattern=r'[^\n,}]+'):
    original = path.read_text()
    edited, count = re.subn(rf'(^\s*"{key}"\s*:\s*){pattern}', lambda m: m[1] + value, original, flags=re.MULTILINE)
    if count != 1:
        raise RuntimeError(f'{path}: expected one active {key}, found {count}')
    path.write_text(edited)

def sensor_transform(bag, points_topic, imu_topic):
    pending = {points_topic, imu_topic}
    frames = {}
    for topic, _, msg in iter_msgs(bag, pending.copy()):
        frames.setdefault(topic, msg.header.frame_id.lstrip('/'))
        if frames.keys() == pending:
            break
    if frames.keys() != pending:
        raise ValueError('LiDAR or IMU messages are missing')
    transforms = {}
    for _, _, msg in iter_msgs(bag, ['/tf_static']):
        for tf in msg.transforms:
            parent = tf.header.frame_id.lstrip('/')
            child = tf.child_frame_id.lstrip('/')
            xyz = tf.transform.translation
            q = tf.transform.rotation
            forward = se3.make_T(se3.quat_to_rot([q.x, q.y, q.z, q.w]), [xyz.x, xyz.y, xyz.z])
            transforms.setdefault(child, {})[parent] = forward
            transforms.setdefault(parent, {})[child] = se3.inv_T(forward)
    source, target = frames[imu_topic], frames[points_topic]
    queue = [(source, np.eye(4))]
    visited = {source}
    for frame, transform in queue:
        if frame == target:
            return target, source, transform
        for neighbor, edge in transforms.get(frame, {}).items():
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, edge @ transform))
    raise ValueError(f'/tf_static is missing {target} <- {source}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bag', required=True, type=Path)
    parser.add_argument('--dst', required=True, type=Path)
    parser.add_argument('--mode', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--points-topic', default='/mapping/points')
    parser.add_argument('--imu-topic', default='/ouster/imu')
    args = parser.parse_args()

    topics = list_topics(args.bag)
    for name in (args.points_topic, args.imu_topic, '/tf_static'):
        if name not in topics or not topics[name][1]:
            parser.error(f'{name} is missing or empty in {args.bag}')
    target, source, transform = sensor_transform(args.bag, args.points_topic, args.imu_topic)
    q = se3.rot_to_quat(transform[:3, :3])
    pose = ', '.join(f'{x:.12g}' for x in (*transform[:3, 3], *q))

    shutil.copytree(Path(get_package_share_directory('glim')) / 'config', args.dst)
    config = args.dst / 'config.json'
    for key in ('config_odometry', 'config_sub_mapping', 'config_global_mapping'):
        filename = f'{key}_{args.mode}.json'
        if not (args.dst / filename).is_file():
            raise FileNotFoundError(args.dst / filename)
        replace(config, key, '"' + filename + '"')
    ros = args.dst / 'config_ros.json'
    replace(ros, 'imu_topic', '"' + args.imu_topic + '"')
    replace(ros, 'points_topic', '"' + args.points_topic + '"')
    replace(ros, 'extension_modules', '[]', r'\[[\s\S]*?\]')
    sensors = args.dst / 'config_sensors.json'
    replace(sensors, 'autoconf_prefer_frame_time', 'true')
    replace(sensors, 'T_lidar_imu', '[' + pose + ']', r'\[[\s\S]*?\]')
    print(f'{target} <- {source}: [{pose}]')
    print(args.dst)

if __name__ == '__main__':
    main()
