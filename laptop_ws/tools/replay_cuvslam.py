#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import yaml
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
from sensor_msgs.msg import Image, Imu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ar_localizer'))
from ar_localizer import se3
from ar_localizer.rs_device import ImuMerger

IR = [f'/ar/raw/infra{i}/image_raw' for i in (1, 2)]
IMU = ['/ar/raw/accel/sample', '/ar/raw/gyro/sample']
COLOR = '/ar/raw/color/image_raw'

def records(bag, topics):
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(bag), storage_id='mcap'), ConverterOptions('', ''))
    available = {topic.name for topic in reader.get_all_topics_and_types()}
    if missing := set(topics) - available:
        raise ValueError(f'Missing topics: {sorted(missing)}')
    reader.set_filter(StorageFilter(topics=topics))
    while reader.has_next():
        topic, data, _ = reader.read_next()
        yield topic, data

def stamp_ns(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec

def motion(bag):
    samples = {}
    for topic, data in records(bag, IMU):
        msg = deserialize_message(data, Imu)
        accel = topic == IMU[0]
        vector = msg.linear_acceleration if accel else msg.angular_velocity
        samples[stamp_ns(msg), 'a' if accel else 'g'] = (vector.x, vector.y, vector.z)
    return [(kind, stamp, xyz) for (stamp, kind), xyz in sorted(samples.items())]

def stereo(bag):
    pending = [{}, {}]
    previous = -1
    for topic, data in records(bag, IR):
        side = IR.index(topic)
        msg = deserialize_message(data, Image)
        stamp = stamp_ns(msg)
        if stamp <= previous:
            continue
        if msg.encoding not in ('mono8', '8UC1'):
            raise ValueError(f'Expected mono8 IR, got {msg.encoding}')
        other = pending[1 - side]
        near = min(other, key=lambda key: abs(key - stamp), default=None)
        if near is not None and abs(near - stamp) <= 1_000_000:
            pair = [msg, other.pop(near)] if side == 0 else [other.pop(near), msg]
            previous = stamp_ns(pair[0])
            yield previous, [np.ascontiguousarray(np.frombuffer(m.data, np.uint8) .reshape(m.height, m.step)[:, :m.width]) for m in pair]
        else:
            pending[side][stamp] = msg
        for queued in pending:
            while queued and (min(queued) <= previous or len(queued) > 12):
                del queued[min(queued)]

def color_frames(bag):
    for _, raw in records(bag, [COLOR]):
        msg = deserialize_message(raw, Image)
        if msg.encoding not in ('bgr8', 'rgb8'):
            raise ValueError(f'Expected RGB or BGR color, got {msg.encoding}')
        image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        image = image.reshape(msg.height, msg.width, 3)
        yield stamp_ns(msg), image if msg.encoding == 'bgr8' else np.ascontiguousarray(image[..., ::-1])

def synchronized_color(bag):
    colors = color_frames(bag)
    left, right = None, next(colors, None)
    stamp = yield
    while True:
        while right is not None and right[0] < stamp:
            left, right = right, next(colors, None)
        near = min((x for x in (left, right) if x is not None), key=lambda x: abs(x[0] - stamp), default=None)
        stamp = yield near if near is not None and abs(near[0] - stamp) <= 50_000_000 else None

def read_recorded_vio(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    by_time = {int(row['t_ns']): row for row in rows}
    if not rows or len(rows) != len(by_time):
        raise ValueError('VIO input CSV requires nonempty, unique stereo timestamps')
    return by_time

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--native-slam', action='store_true')
    modes.add_argument('--project', action='store_true')
    ap.add_argument('--seconds', type=float)
    ap.add_argument('--vio-input', type=Path)
    ap.add_argument('--project-device', choices=('cpu', 'cuda'))
    ap.add_argument('--blackout', type=float, nargs=2, metavar=('START', 'END'), action='append')
    ap.add_argument('--check-input', action='store_true')
    args = ap.parse_args()
    if args.blackout is not None and not all(0 <= a < b < float('inf') for a, b in args.blackout):
        ap.error('--blackout requires finite times with 0 <= START < END')
    blacked = lambda t: args.blackout is not None and any(a <= t < b for a, b in args.blackout)
    if args.vio_input is not None and (not args.project or args.check_input):
        ap.error('--vio-input requires --project without --check-input')
    if args.project_device is not None and not args.project:
        ap.error('--project-device requires --project')
    info = json.loads((args.bag / 'snapshot/realsense_calibration.json').read_text())
    cfg = yaml.safe_load((args.bag / 'snapshot/config.yaml').read_text())
    if args.project_device is not None:
        cfg['device'] = args.project_device
    left, right = (info['video'][name] for name in ('infra1', 'infra2'))
    rig = SimpleNamespace(size=(left['width'], left['height']), K_ir=np.array(left['K']), K_ir_right=np.array(right['K']), T_ir1_ir2=np.array(info['T_ir1_ir2']), T_ir1_imu=np.array(info['T_ir1_accel']), use_imu=True, imu_frequency=info['gyro_hz'])
    T_ir1_color = np.array(info['T_ir1_color'])
    native = None
    project = None
    saved_vio = read_recorded_vio(args.vio_input) if args.vio_input is not None else None
    T_color_ir1 = se3.inv_T(T_ir1_color)
    if not args.check_input:
        if saved_vio is None:
            from ar_localizer.vio import StereoVIO
            native = StereoVIO(rig, cfg['vio'], native_slam=args.native_slam)
        if args.project:
            from replay_project_localizer import ProjectLocalizer
            project = ProjectLocalizer(cfg, args.bag / 'snapshot/vdb', np.array(info['video']['color']['K']))
            color_at = synchronized_color(args.bag)
            next(color_at)
    samples = motion(args.bag) if saved_vio is None else []
    if saved_vio is None and {kind for kind, _, _ in samples} != {'a', 'g'}:
        raise ValueError('The recording needs both accelerometer and gyroscope samples')
    merger = ImuMerger()
    idx = count = 0
    start = None
    axes = ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw']
    pose_kinds = ('vio', 'slam', 'project')
    with args.out.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['t_ns', 'imu_samples', 'track_ms', *[f'{kind}_{axis}' for kind in pose_kinds for axis in axes], 'blackout', 'map_event', 'reloc_ok', 'reloc_inliers', 'reloc_ms', 'map_fix'])
        for stamp, images in stereo(args.bag):
            if start is None:
                start = stamp
                while idx < len(samples) and samples[idx][1] < stamp - 100_000_000:
                    idx += 1
            elapsed = (stamp - start) / 1e9
            if args.seconds is not None and elapsed > args.seconds:
                break
            end = idx
            while end < len(samples) and samples[end][1] <= stamp + 20_000_000:
                end += 1
            merger.push(samples[idx:end])
            idx = end
            imu = merger.pop_before(stamp)
            count += 1
            obscured = blacked(elapsed)
            row = [stamp, len(imu), '', *([''] * (7 * len(pose_kinds))), int(obscured), '', '', '', '', '']
            vio_pose = None
            if native is not None:
                if obscured:
                    images = [np.zeros_like(image) for image in images]
                t0 = time.perf_counter()
                for ti, accel, gyro in imu:
                    native.add_imu(ti, accel, gyro)
                vio_pose = native.track(stamp, *images)
                row[2] = (time.perf_counter() - t0) * 1000
                for offset, T in ((3, vio_pose), (10, native.last_slam_pose)):
                    if T is not None:
                        pos, quat = se3.T_to_pose_msg_fields(T @ T_ir1_color)
                        row[offset:offset + 7] = [*pos, *quat]
            if saved_vio is not None:
                reference = saved_vio.get(stamp)
                if reference is None or reference.get('blackout') != str(int(obscured)):
                    raise ValueError(f'VIO CSV does not match the stereo timestamp or blackout state at {stamp}')
                fields = [reference[f'vio_{axis}'] for axis in axes]
                row[1:3] = [reference['imu_samples'], reference['track_ms']]
                row[3:10] = fields
                if all(fields):
                    values = np.asarray(fields, dtype=float)
                    vio_pose = se3.make_T(se3.quat_to_rot(values[3:]), values[:3]) @ T_color_ir1
            if project is not None:
                color = color_at.send(stamp)
                if color is not None and args.blackout is not None:
                    color_elapsed = (color[0] - start) / 1e9
                    if blacked(color_elapsed):
                        color = color[0], np.zeros_like(color[1])
                map_pose = project.update(stamp, elapsed, vio_pose, color, T_ir1_color)
                if map_pose is not None:
                    pos, quat = se3.T_to_pose_msg_fields(map_pose)
                    row[17:24] = [*pos, *quat]
                r = project.last_result
                row[25:] = [project.aligner.last_event, *([int(r['ok']), r.get('inliers', 0), r.get('time_ms', '')] if r else ['', '', '']), int(project.last_map_fix)]
            writer.writerow(row)
    if count == 0:
        raise ValueError('No synchronized stereo frames found')
    source = f'VIO reused from {args.vio_input}' if saved_vio is not None else f'{len(samples)} IMU samples in bag'
    print(f'{count} stereo pairs, {source}, CSV: {args.out}')

if __name__ == '__main__':
    main()
