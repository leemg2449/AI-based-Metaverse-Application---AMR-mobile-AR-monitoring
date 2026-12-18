#!/usr/bin/env python3
import argparse
import json
import math
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import small_gicp
import yaml
from scipy.spatial import cKDTree

import se3
from glim_to_map import load_tum, save_tum
from pcio import write_pcd_xyz

def align_maps(base, new, seed, radius):
    initial = se3.planar_T(seed[0], seed[1], math.radians(seed[2]))
    base_overlap = base[(base[:, 2] > 0.10) & (base[:, 2] < 2.4) & (np.linalg.norm(base[:, :2] - initial[:2, 3], axis=1) < radius + 0.65)]
    new_overlap = new[(new[:, 2] > 0.10) & (new[:, 2] < 2.4) & (np.linalg.norm(new[:, :2], axis=1) < radius)]
    if min(len(base_overlap), len(new_overlap)) < 250:
        raise ValueError('Insufficient wall or object points around the start pose.')
    target, tree = small_gicp.preprocess_points(base_overlap.astype(np.float64), downsampling_resolution=0.10, num_threads=4)
    source, _ = small_gicp.preprocess_points(new_overlap.astype(np.float64), downsampling_resolution=0.10, num_threads=4)
    T = initial
    for radius_m in (0.55, 0.25):
        result = small_gicp.align(target, source, tree, init_T_target_source=T, registration_type='GICP', max_correspondence_distance=radius_m, num_threads=4)
        candidate = result.T_target_source
        T = se3.planar_T(candidate[0, 3], candidate[1, 3], se3.yaw_of(candidate))

    distance, _ = cKDTree(target.points()[:, :3]).query(se3.transform_points(T, source.points()[:, :3]))
    inliers = distance < 0.22
    overlap = float(inliers.mean())
    median_error = float(np.median(distance[inliers])) if inliers.any() else math.inf
    shift = float(np.linalg.norm(T[:2, 3] - initial[:2, 3]))
    yaw = abs(math.degrees(se3.yaw_of(se3.inv_T(initial) @ T)))
    quality = {'overlap': overlap, 'median_error_m': median_error, 'seed_shift_m': shift, 'seed_yaw_deg': yaw}
    if overlap < 0.45 or median_error > 0.10 or shift > 0.65 or yaw > 12.0:
        raise ValueError(f'Overlap check failed: {quality}. Check the start pose and captured overlap.')
    return T, quality

def novel_points(base, extra, voxel=0.05):
    keys = np.floor(np.vstack((base, extra)).astype(np.float64) / voxel).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return extra[np.sort(first[first >= len(base)]) - len(base)]

def extend_visual_db(base_dir, new_dir, output, T):
    base_meta = json.loads((base_dir / 'meta.json').read_text())
    new_meta = json.loads((new_dir / 'meta.json').read_text())
    descriptors = [np.load(directory / 'global_desc.npy') for directory in (base_dir, new_dir)]
    for meta, desc in zip((base_meta, new_meta), descriptors):
        if meta.get('coordinate_frame') != 'map' or len(desc) != len(meta['keyframes']):
            raise ValueError('Expected a map-frame visual DB with one descriptor per keyframe.')
    if any(base_meta[key] != new_meta[key] for key in ('retrieval', 'width', 'height')):
        raise ValueError('Both DBs must use the same retrieval method and image resolution.')
    if any(not np.allclose(base_meta[key], new_meta[key], rtol=0, atol=1e-3) for key in ('K', 'D')):
        raise ValueError('Camera intrinsics differ. Use the camera and resolution from the base session.')

    for folder in ('images', 'depth', 'feats'):
        shutil.copytree(base_dir / folder, output / folder)
    keyframes = list(base_meta['keyframes'])
    for frame in new_meta['keyframes']:
        old_name = frame['name']
        name = f'extension_{len(keyframes):06d}'
        for folder, suffix in (('images', '.jpg'), ('depth', '.png')):
            shutil.copy2(new_dir / folder / (old_name + suffix), output / folder / (name + suffix))
        with np.load(new_dir / 'feats' / (old_name + '.npz')) as stored:
            tensors = dict(stored)
        points = tensors['pts3d']
        valid = np.isfinite(points).all(axis=1)
        points[valid] = se3.transform_points(T, points[valid])
        np.savez(output / 'feats' / (name + '.npz'), **tensors)
        pose = T @ np.asarray(frame['T_map_color'], dtype=float)
        keyframes.append({**frame, 'name': name, 'T_map_color': pose.tolist()})

    np.save(output / 'global_desc.npy', np.concatenate(descriptors))
    meta = {**base_meta, 'keyframes': keyframes, 'source_databases': [str(base_dir), str(new_dir)]}
    (output / 'meta.json').write_text(json.dumps(meta))
    return len(keyframes)

def save_topdown(path, base, extra):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8))
    for points, label, color in ((base, 'Existing map', '0.55'), (extra, 'New points', 'tab:blue')):
        visible = points[(points[:, 2] > 0.10) & (points[:, 2] < 2.2)]
        ax.scatter(visible[:, 0], visible[:, 1], s=1, label=label, c=color)
    ax.set(xlabel='map x (m)', ylabel='map y (m)', aspect='equal')
    ax.legend()
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)

def extend(workspace, base_name, new_name, output_name, seed, radius):
    data = workspace / 'data'
    base_dir, new_dir = (data / 'map' / name for name in (base_name, new_name))
    base_db = data / 'vdb' / base_name
    base_config = workspace / 'ar_localizer' / f'config.{base_name}.yaml'
    if not base_dir.is_dir():
        previous = data / 'extensions' / base_name
        base_dir, base_db, base_config = previous / 'map', previous / 'vdb', previous / 'config.yaml'
    dest = data / 'extensions' / output_name
    if dest.exists():
        raise ValueError(f'Output already exists: {dest}')
    base, new = (np.load(directory / 'map_points.npy') for directory in (base_dir, new_dir))
    T, quality = align_maps(base, new, seed, radius)
    print(f'[overlap] {quality}')
    extra = novel_points(base, se3.transform_points(T, new).astype(np.float32))
    if not len(extra):
        raise ValueError('No new voxels found after registration.')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f'.{output_name}_') as temporary:
        stage = Path(temporary) / 'result'
        map_dir, db_dir = stage / 'map', stage / 'vdb'
        map_dir.mkdir(parents=True)
        points = np.vstack((base, extra))
        np.save(map_dir / 'map_points.npy', points)
        old_occ = np.load(base_dir / 'map_occ_points.npy')
        np.save(map_dir / 'map_occ_points.npy', np.vstack((old_occ, extra[extra[:, 2] > 0.06])))
        write_pcd_xyz(map_dir / 'map.pcd', points)
        np.savetxt(map_dir / 'T_map_new_map.txt', T, fmt='%.9f')
        for name in ('traj_base_map.tum', 'traj_lidar_map.tum'):
            old_stamps, old_poses = load_tum(base_dir / name)
            new_stamps, new_poses = load_tum(new_dir / name)
            stamps = np.concatenate((old_stamps, new_stamps))
            poses = old_poses + [T @ pose for pose in new_poses]
            order = np.argsort(stamps, kind='stable')
            save_tum(map_dir / name, stamps[order], [poses[i] for i in order])
        shutil.copy2(base_dir / 'extrinsics.yaml', map_dir / 'extrinsics.yaml')
        save_topdown(map_dir / 'topdown.png', base, extra)
        count = extend_visual_db(base_db, data / 'vdb' / new_name, db_dir, T)
        config = yaml.safe_load(base_config.read_text())
        config.pop('preview_map_points', None)
        config.pop('preview_reference_map', None)
        config.update(db_path=str(dest / 'vdb'), occ_points=str(dest / 'map' / 'map_occ_points.npy'), extrinsics=str(dest / 'map' / 'extrinsics.yaml'))
        (stage / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        (stage / 'overlap.json').write_text(json.dumps(quality, indent=2))
        stage.rename(dest)
    print(f'[save] {dest} | {len(extra):,} new points | {count} keyframes')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='mapping_01')
    parser.add_argument('--new', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', nargs=3, type=float, default=(0., 0., 0.), metavar=('X', 'Y', 'YAW_DEG'))
    parser.add_argument('--radius', type=float, default=2.8)
    args = parser.parse_args()
    if len({args.base, args.new, args.output}) != 3 or any(not re.fullmatch(r'[A-Za-z0-9_-]+', s) for s in (args.base, args.new, args.output)):
        parser.error('Use distinct names containing letters, numbers, hyphen or underscore.')
    if not np.isfinite([*args.seed, args.radius]).all() or args.radius <= 0:
        parser.error('The initial pose must be finite and the overlap radius positive.')
    try:
        extend(Path(__file__).resolve().parents[1], args.base, args.new, args.output, args.seed, args.radius)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')

if __name__ == '__main__':
    main()
