#!/usr/bin/env python3
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from bag_utils import cloud_xyz, iter_msgs, list_topics, rgbd_frames, stamp_sec
import se3

CAMERA = '/camera/camera'
COLOR = CAMERA + '/color/image_raw'
DEPTH = CAMERA + '/aligned_depth_to_color/image_raw'
INFO = CAMERA + '/color/camera_info'
OPTICAL_AXES = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
MIN_DEPTH = 0.45
MAX_DEPTH = 5.0

@dataclass
class Scene:
    name: str
    lidar: np.ndarray
    camera: np.ndarray
    normals: np.ndarray
    K: np.ndarray
    D: np.ndarray
    image: np.ndarray
    delta_ms: float
    tree: cKDTree

def depth_cloud(depth, K, D):
    rows, cols = np.mgrid[0:depth.shape[0]:3, 0:depth.shape[1]:3]
    z = depth[rows, cols].astype(np.float64) * 0.001
    pixels = np.stack((cols, rows), axis=-1).reshape(-1, 1, 2).astype(np.float64)
    rays = cv2.undistortPoints(pixels, K, D).reshape(*z.shape, 2)
    xyz = np.concatenate((rays * z[..., None], z[..., None]), axis=2)
    center = xyz[1:-1, 1:-1]
    sides = (xyz[1:-1, 2:], xyz[1:-1, :-2], xyz[2:, 1:-1], xyz[:-2, 1:-1])
    center_z = center[..., 2]
    smooth = (center_z >= MIN_DEPTH) & (center_z <= MAX_DEPTH)
    for side in sides:
        smooth &= np.abs(side[..., 2] - center_z) < 0.035 + 0.015 * center_z
    normals = np.cross(sides[0] - sides[1], sides[2] - sides[3])
    norms = np.linalg.norm(normals, axis=2)
    valid = smooth & (norms > 1e-8)
    return center[valid], normals[valid] / norms[valid, None]

def load_scene(bag, seconds):
    topics = list_topics(bag)
    lidar_topic = next((name for name in ('/mapping/points', '/ouster/points') if topics.get(name, ('', 0))[1]), None)
    if lidar_topic is None:
        raise ValueError(f'{bag}: no Ouster point cloud')
    target = None
    frames = []
    for frame in rgbd_frames(bag, COLOR, DEPTH, INFO):
        stamp = frame[0]
        if target is None:
            target = stamp + seconds
        if stamp > target + 0.5:
            break
        if stamp >= target - 0.5:
            frames.append(frame)
    if not frames:
        raise ValueError(f'{bag}: no paired RGB/depth frame near {seconds:.1f} s')

    best = None
    stamps = np.array([frame[0] for frame in frames])
    for _, _, cloud in iter_msgs(bag, [lidar_topic]):
        cloud_stamp = stamp_sec(cloud)
        if cloud_stamp > target + 0.6:
            break
        deltas = cloud_stamp - stamps
        valid = np.flatnonzero(np.abs(deltas) <= 0.1)
        if len(valid):
            costs = np.abs(stamps[valid] - target) + 2 * np.abs(deltas[valid])
            candidate = int(costs.argmin())
            if best is None or costs[candidate] < best[0]:
                index = valid[candidate]
                best = costs[candidate], deltas[index], cloud, frames[index]
    if best is None:
        raise ValueError(f'{bag}: no Ouster/RGB-D pair within 100 ms near {seconds:.1f} s')
    _, delta, cloud, (_, image, depth, K, D) = best
    if cloud.header.frame_id != 'os_sensor':
        raise ValueError(f'{bag}: expected os_sensor, got {cloud.header.frame_id}')
    lidar = cloud_xyz(cloud)
    distance = np.linalg.norm(lidar, axis=1)
    lidar = lidar[(distance > 0.4) & (distance < 6.5)]
    _, ids = np.unique(np.floor(lidar / 0.035).astype(np.int32), axis=0, return_index=True)
    lidar = lidar[ids]
    points, normals = depth_cloud(depth, K, D)
    if min(len(lidar), len(points)) < 500:
        raise ValueError(f'{bag}: insufficient valid lidar/depth points')
    return Scene(bag.name, lidar, points, normals, K, D, image, delta * 1000, cKDTree(points))

def project(points, scene):
    if np.any(scene.D):
        return cv2.projectPoints(points, np.zeros(3), np.zeros(3), scene.K, scene.D)[0].reshape(-1, 2)
    return (points @ scene.K[:2, :].T) / points[:, 2, None]

def visible_points(scene, T_camera_lidar, margin):
    points = se3.transform_points(T_camera_lidar, scene.lidar)
    points = points[(points[:, 2] > MIN_DEPTH) & (points[:, 2] < MAX_DEPTH)]
    uv = project(points, scene)
    h, w = scene.image.shape[:2]
    visible = ((uv[:, 0] >= margin) & (uv[:, 0] < w - margin) & (uv[:, 1] >= margin) & (uv[:, 1] < h - margin))
    return points[visible], uv[visible]

def neighbors(scene, T):
    points, _ = visible_points(scene, T, margin=8)
    distance, ids = scene.tree.query(points, k=1)
    return points, distance, ids

def registration_step(scenes, T, gate):
    rows, values = [], []
    for scene in scenes:
        points, distances, ids = neighbors(scene, T)
        keep = distances < gate
        if keep.sum() < 50:
            continue
        normals = scene.normals[ids[keep]]
        p = points[keep]
        residual = np.einsum('ij,ij->i', normals, p - scene.camera[ids[keep]])
        weight = np.sqrt(np.minimum(1., (gate / 3.) / np.maximum(np.abs(residual), 1e-8)) / len(p))
        rows.append(np.c_[np.cross(p, normals), normals] * weight[:, None])
        values.append(-residual * weight)
    if not rows:
        raise ValueError('No overlapping surfaces near the initial transform')
    jacobian = np.concatenate(rows)
    step, _, _, _ = np.linalg.lstsq(jacobian, np.concatenate(values), rcond=1e-4)
    if not np.isfinite(step).all():
        raise ValueError('Non-finite registration step')
    if np.linalg.norm(step[:3]) > 0.10 or np.linalg.norm(step[3:]) > 0.15:
        step *= min(0.10 / max(np.linalg.norm(step[:3]), 1e-12), 0.15 / max(np.linalg.norm(step[3:]), 1e-12), 1.)
    return step, jacobian

def fit(scenes, seed):
    T = seed.copy()
    for gate in (0.35, 0.20, 0.12, 0.07):
        for _ in range(18):
            step, _ = registration_step(scenes, T, gate)
            T = se3.make_T(Rotation.from_rotvec(step[:3]).as_matrix(), step[3:]) @ T
            if np.linalg.norm(step[:3]) < 0.0003 and np.linalg.norm(step[3:]) < 0.0005:
                break
    _, jac = registration_step(scenes, T, 0.07)
    s = np.linalg.svd(jac, compute_uv=False)
    return T, float(s[-1] / s[0])

def metrics(scene, T):
    _, distances, _ = neighbors(scene, T)
    inside = distances < 0.07
    return {'projected_points': int(len(distances)), 'matches_within_7cm': int(inside.sum()), 'overlap_7cm': float(inside.mean()) if len(inside) else 0., 'median_nn_m': float(np.median(distances)) if len(distances) else None}

def pose_difference(first, second):
    delta = first @ se3.inv_T(second)
    return float(np.linalg.norm(first[:3, 3] - second[:3, 3])), float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()))

def overlay(scene, T, destination):
    points, uv = visible_points(scene, T, margin=1)
    image = scene.image.copy()
    depth_colors = cv2.applyColorMap(np.clip(points[:, 2] / MAX_DEPTH * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO) if len(points) else []
    for index in np.argsort(-points[:, 2]):
        u, v = np.rint(uv[index]).astype(int)
        cv2.circle(image, (u, v), 1, tuple(map(int, depth_colors[index, 0])), -1)
    if not cv2.imwrite(str(destination), np.hstack((scene.image, image))):
        raise OSError(f'Could not write {destination}')

def load_seed(args):
    if args.seed:
        raw = json.loads(args.seed.read_text())
        pose = np.asarray(raw.get('results', raw).get('T_lidar_camera'), dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-8:
            raise ValueError('Seed JSON must contain a valid seven-element T_lidar_camera')
        return se3.make_T(se3.quat_to_rot(pose[3:]), pose[:3])
    roll, pitch, yaw = np.radians([args.roll_deg, args.pitch_down_deg, args.yaw_deg])
    return se3.make_T(se3.rpy_to_rot(roll, pitch, yaw) @ OPTICAL_AXES, args.xyz)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bags', nargs='+', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--at', type=float, default=1.)
    seed = parser.add_mutually_exclusive_group()
    seed.add_argument('--xyz', type=float, nargs=3, metavar=('X', 'Y', 'Z'))
    seed.add_argument('--seed', type=Path)
    parser.add_argument('--yaw-deg', type=float, default=0.)
    parser.add_argument('--pitch-down-deg', type=float, default=0.)
    parser.add_argument('--roll-deg', type=float, default=0.)
    parser.add_argument('--export-only', action='store_true')
    args = parser.parse_args()
    if args.out.exists() or args.at < 0 or not np.isfinite(args.at):
        parser.error('Choose a new output directory and a non-negative frame time')
    if len({bag.name for bag in args.bags}) != len(args.bags):
        parser.error('Bag directory names must be distinct')
    if not args.export_only and (len(args.bags) < 2 or (args.xyz is None and args.seed is None)):
        parser.error('Use two or more stationary bags and --xyz or --seed for registration')
    if args.xyz is not None and not np.isfinite([*args.xyz, args.yaw_deg, args.pitch_down_deg, args.roll_deg]).all():
        parser.error('Initial pose must be finite')

    scenes = [load_scene(bag, args.at) for bag in args.bags]
    if args.export_only:
        args.out.mkdir(parents=True)
        for scene in scenes:
            np.save(args.out / f'{scene.name}_lidar.npy', scene.lidar.astype(np.float32))
            np.save(args.out / f'{scene.name}_camera.npy', scene.camera.astype(np.float32))
        print(f'XYZ clouds: {args.out}')
        return
    T_seed = se3.inv_T(load_seed(args))
    T, constraint = fit(scenes, T_seed)
    args.out.mkdir(parents=True)
    T_lidar_color = se3.inv_T(T)
    motion_m, motion_deg = pose_difference(T_lidar_color, se3.inv_T(T_seed))
    rejected = []
    report = {'seed_delta_m': motion_m, 'seed_delta_deg': motion_deg, 'jacobian_singular_ratio': constraint, 'scenes': {}}
    if constraint < 0.015:
        rejected.append('weak geometric constraints; include walls or objects with different normals')
    if motion_m > 0.50 or motion_deg > 30:
        rejected.append('solution moved too far from the mounting estimate')
    for scene in scenes:
        base = metrics(scene, T_seed)
        final = metrics(scene, T)
        report['scenes'][scene.name] = {'sensor_delta_ms': scene.delta_ms, 'seed': base, 'final': final}
        print(f'{scene.name}: {final["matches_within_7cm"]} matches, ' f'{final["overlap_7cm"]:.1%} overlap, median {final["median_nn_m"]} m')
        overlay(scene, T, args.out / f'{scene.name}_reprojection.jpg')
        if final['matches_within_7cm'] < 200 or final['overlap_7cm'] < 0.30:
            rejected.append(f'{scene.name}: insufficient matched surface coverage')
        if base['overlap_7cm'] - final['overlap_7cm'] > 0.08:
            rejected.append(f'{scene.name}: overlap decreased relative to the seed')
    if len(scenes) >= 3:
        for index, scene in enumerate(scenes):
            other = scenes[:index] + scenes[index + 1:]
            try:
                prediction, condition = fit(other, T_seed)
                dist, angle = pose_difference(T_lidar_color, se3.inv_T(prediction))
                check = metrics(scene, prediction)
                check.update({'delta_m': dist, 'delta_deg': angle})
                report['scenes'][scene.name]['held_out'] = check
                if condition < 0.01 or dist > 0.10 or angle > 5 or check['overlap_7cm'] < 0.25:
                    rejected.append(f'{scene.name}: inconsistent when held out')
            except ValueError as error:
                rejected.append(f'{scene.name}: holdout fit failed: {error}')
    report['rejected'] = rejected
    (args.out / 'quality.json').write_text(json.dumps(report, indent=2) + '\n')
    if rejected:
        raise SystemExit('Calibration rejected: ' + '; '.join(rejected))
    pose = [*T_lidar_color[:3, 3], *se3.rot_to_quat(T_lidar_color[:3, :3])]
    (args.out / 'calib.json').write_text(json.dumps({'results': {'T_lidar_camera': pose}}, indent=2) + '\n')
    print(f'Calibration: {args.out / "calib.json"}')

if __name__ == '__main__':
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error)) from error
