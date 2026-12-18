#!/usr/bin/env python3
import argparse
from collections import deque
from pathlib import Path
import shutil
import tempfile

import numpy as np
from rosbag2_py import ConverterOptions, SequentialWriter, StorageOptions, TopicMetadata
from rosbags.rosbag2 import Reader

from bag_utils import TYPESTORE, iter_msgs
from check_mapping_bag import CROPPED_LIDAR, IMU, RAW_LIDAR, STATIC_TF
import se3

def static_frame_graph(bag):
    graph = {}
    for _, _, message in iter_msgs(bag, [STATIC_TF]):
        for tf in message.transforms:
            parent = tf.header.frame_id.lstrip('/')
            child = tf.child_frame_id.lstrip('/')
            p, q = tf.transform.translation, tf.transform.rotation
            transform = se3.make_T(se3.quat_to_rot([q.x, q.y, q.z, q.w]), [p.x, p.y, p.z])
            graph.setdefault(child, {})[parent] = transform
            graph.setdefault(parent, {})[child] = se3.inv_T(transform)
    return graph

def transform_between(graph, source, target):
    queue = deque([(source, np.eye(4))])
    seen = {source}
    while queue:
        current, transform = queue.popleft()
        if current == target:
            return transform
        for next_frame, step in graph.get(current, {}).items():
            if next_frame not in seen:
                seen.add(next_frame)
                queue.append((next_frame, step @ transform))
    raise ValueError(f'/tf_static is missing {target} <- {source}')

def crop_platform(cloud, cloud_in_platform, lidar_origin_in_platform, padding_m=0.15):
    fields = {field.name: field for field in cloud.fields}
    xyz = [fields[name] for name in ('x', 'y', 'z')]
    stride = cloud.point_step
    if any(f.datatype != 7 or f.count != 1 or f.offset + 4 > stride for f in xyz):
        raise ValueError('Expected valid FLOAT32 x/y/z fields')
    if cloud.row_step < cloud.width * stride or len(cloud.data) < cloud.height * cloud.row_step:
        raise ValueError('Invalid PointCloud2 dimensions')
    shape = (cloud.height, cloud.width)
    strides = (cloud.row_step, stride)
    dtype = np.dtype('>f4' if cloud.is_bigendian else '<f4')
    values = [np.ndarray(shape, dtype, cloud.data, offset=f.offset, strides=strides) for f in xyz]
    rotation = cloud_in_platform[:2, :3]
    offset = cloud_in_platform[:2, 3] - lidar_origin_in_platform[:2]
    x, y = np.einsum('ki,ihw->khw', rotation, np.stack(values)) + offset[:, None, None]
    eps = 1e-6 + padding_m
    inside = (x >= -.85 - eps) & (x <= .50 + eps) & (y >= -.10 - eps) & (y <= .55 + eps)
    packets = np.ndarray((*shape, stride), np.uint8, cloud.data, strides=(*strides, 1))
    cloud.data = packets[~inside].reshape(-1)
    cloud.height = 1
    cloud.width = len(cloud.data) // stride
    cloud.row_step = len(cloud.data)
    return cloud

def prepare(bag, output, padding_m=0.15):
    if output.exists() or not output.parent.is_dir():
        raise ValueError(f'Output must be a new directory inside an existing directory. {output}')
    graph = static_frame_graph(bag)
    lidar_origin = transform_between(graph, 'os_lidar', 'base_link')[:3, 3]
    frames = {}
    scans = 0
    with Reader(bag) as reader, tempfile.TemporaryDirectory(prefix='.lidar-bag-', dir=output.parent) as staging:
        connections = [conn for conn in reader.connections if conn.topic in (RAW_LIDAR, IMU, STATIC_TF)]
        if {conn.topic for conn in connections} != {RAW_LIDAR, IMU, STATIC_TF}:
            raise ValueError('Raw point cloud, IMU and static TF are required')
        expected_scans = sum(conn.msgcount for conn in connections if conn.topic == RAW_LIDAR)
        required = expected_scans * 1024 * 1024 + 1024**3
        if shutil.disk_usage(output.parent).free < required:
            raise ValueError(f'Leave {required / 1024**3:.1f} GiB free on the processing disk. {output.parent}')
        stage = Path(staging) / output.name
        storage = StorageOptions(uri=str(stage), storage_id='mcap')
        storage.storage_preset_profile = 'zstd_fast'
        storage.max_bagfile_size = 2 * 1024**3
        storage.max_cache_size = 128 * 1024**2
        writer = SequentialWriter()
        writer.open(storage, ConverterOptions('cdr', 'cdr'))
        try:
            topics = {}
            for conn in connections:
                topic = CROPPED_LIDAR if conn.topic == RAW_LIDAR else conn.topic
                if topic not in topics:
                    writer.create_topic(TopicMetadata(name=topic, type=conn.msgtype, serialization_format='cdr'))
                    topics[topic] = conn.msgtype
            for conn, receive_ns, raw in reader.messages(connections=connections):
                topic = conn.topic
                if topic == RAW_LIDAR:
                    cloud = TYPESTORE.deserialize_cdr(raw, conn.msgtype)
                    frame = cloud.header.frame_id.lstrip('/')
                    if frame not in frames:
                        frames[frame] = transform_between(graph, frame, 'base_link')
                    trimmed = crop_platform(cloud, frames[frame], lidar_origin, padding_m)
                    raw = TYPESTORE.serialize_cdr(trimmed, conn.msgtype)
                    scans += 1
                    topic = CROPPED_LIDAR
                writer.write(topic, bytes(raw), receive_ns)
        finally:
            writer.close()
        if scans < 10 or scans != expected_scans:
            raise ValueError(f'Expected {expected_scans} scans and at least ten, got {scans}')
        stage.rename(output)
    print(f'[save] {output}, {scans} cropped Ouster scans, original RGB-D bag preserved')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('raw_bag', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--padding-m', type=float, default=0.15)
    a = parser.parse_args()
    if not np.isfinite(a.padding_m) or a.padding_m < 0:
        parser.error('--padding-m must be finite and nonnegative')
    try:
        prepare(a.raw_bag.resolve(), a.output.resolve(), a.padding_m)
    except Exception as err:
        parser.exit(1, f'{err}\n')

if __name__ == '__main__':
    main()
