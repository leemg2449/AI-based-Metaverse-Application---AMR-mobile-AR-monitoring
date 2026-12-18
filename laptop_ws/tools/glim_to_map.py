#!/usr/bin/env python3
import argparse
import math
import os
from pathlib import Path

import numpy as np

import extrinsics_io
import se3
from pcio import read_ply_xyz, write_pcd_xyz

def load_tum(path):
    A = np.loadtxt(path, ndmin=2)
    if A.shape[0] < 2 or A.shape[1] != 8 or not np.isfinite(A).all():
        raise ValueError(f'Invalid or empty GLIM trajectory: {path}')
    Ts = [se3.make_T(se3.quat_to_rot(r[4:8]), r[1:4]) for r in A]
    return A[:, 0], Ts

def save_tum(path, t, Ts):
    with open(path, 'w') as f:
        for ti, T in zip(t, Ts):
            q = se3.rot_to_quat(T[:3, :3])
            f.write('%.9f %.6f %.6f %.6f %.9f %.9f %.9f %.9f\n' % (ti, *T[:3, 3], *q))

def voxel(P, v):
    k = np.floor(P / v).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return P[np.sort(idx)]

def load_glim_points(dump):
    clouds = []
    for point_file in sorted(Path(dump).glob('[0-9]*/points_compact.bin')):
        lines = (point_file.parent / 'data.txt').read_text().splitlines()
        pose_index = next(i for i, line in enumerate(lines) if line.strip() == 'T_world_origin:')
        pose = np.array([[float(value) for value in row.split()] for row in lines[pose_index + 1:pose_index + 5]])
        points = np.fromfile(point_file, dtype='<f4').reshape(-1, 3)
        if len(points):
            clouds.append(se3.transform_points(pose, points))
    if not clouds:
        raise ValueError(f'No GLIM submap points in {dump}')
    return np.concatenate(clouds)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dump', required=True)
    ap.add_argument('--ply')
    ap.add_argument('--out', default=os.path.expanduser('~/amr_ar_ws/data/map'))
    ap.add_argument('--extrinsics', default=extrinsics_io.DEFAULT)
    ap.add_argument('--voxel', type=float, default=0.05)
    ap.add_argument('--floor-margin', type=float, default=0.06)
    a = ap.parse_args()

    T_base_lidar, _, _ = extrinsics_io.current(a.extrinsics)
    T_lidar_base = se3.inv_T(T_base_lidar)

    t, T_w_l = load_tum(os.path.join(a.dump, 'traj_lidar.txt'))
    P = read_ply_xyz(a.ply) if a.ply else load_glim_points(a.dump)
    P = P[np.isfinite(P).all(axis=1)]
    if not len(P):
        raise SystemExit('The map has no finite points')
    os.makedirs(a.out, exist_ok=True)
    T_w_b0 = T_w_l[0] @ T_lidar_base
    r0, p0, _ = se3.rot_to_rpy(T_w_b0[:3, :3])
    print('[info] first base pose in GLIM world: xyz=%s roll=%.2f pitch=%.2f deg (should be ~0 on flat floor)' % (np.round(T_w_b0[:3, 3], 3), math.degrees(r0), math.degrees(p0)))
    T_w_m = se3.make_T(se3.rpy_to_rot(0, 0, se3.yaw_of(T_w_b0)), T_w_b0[:3, 3])
    T_m_w = se3.inv_T(T_w_m)
    np.savetxt(os.path.join(a.out, 'T_map_world.txt'), T_m_w, fmt='%.9f')

    T_m_l = [T_m_w @ T for T in T_w_l]
    T_m_b = [T @ T_lidar_base for T in T_m_l]
    save_tum(os.path.join(a.out, 'traj_lidar_map.tum'), t, T_m_l)
    save_tum(os.path.join(a.out, 'traj_base_map.tum'), t, T_m_b)
    zb = np.array([T[2, 3] for T in T_m_b])
    print('[traj] %d poses, %.1f s, base z in map: mean=%.3f min=%.3f max=%.3f (flat floor -> ~0)' % (len(t), t[-1] - t[0], zb.mean(), zb.min(), zb.max()))

    print('[map] %d input points' % len(P))
    P = se3.transform_points(T_m_w, P)
    P = voxel(P, a.voxel).astype(np.float32)

    bxy = np.array([T[:2, 3] for T in T_m_b])
    near = np.zeros(len(P), bool)
    for c in bxy[::max(1, len(bxy) // 200)]:
        near |= np.linalg.norm(P[:, :2] - c, axis=1) < 2.0
    zz = P[near & (np.abs(P[:, 2]) < 0.3), 2]
    if len(zz):
        hist, edges = np.histogram(zz, bins=60, range=(-0.3, 0.3))
        fz = 0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1])
        print('[floor] dominant height near trajectory = %.3f m  (|value| > 0.05 -> re-check T_base_lidar)' % fz)

    np.save(os.path.join(a.out, 'map_points.npy'), P)
    occ = P[P[:, 2] > a.floor_margin]
    np.save(os.path.join(a.out, 'map_occ_points.npy'), occ)
    write_pcd_xyz(os.path.join(a.out, 'map.pcd'), P)
    print('[save] map.pcd / map_points.npy: %d pts, map_occ_points.npy: %d pts -> %s' % (len(P), len(occ), a.out))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        S = P[np.random.default_rng(0).choice(len(P), min(len(P), 300000), replace=False)]
        S = S[(S[:, 2] > 0.1) & (S[:, 2] < 2.0)]
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.scatter(S[:, 0], S[:, 1], s=0.2, c=S[:, 2], cmap='viridis')
        ax.plot(bxy[:, 0], bxy[:, 1], 'r-', lw=1.5, label='base_link trajectory')
        ax.plot([0, 0.5], [0, 0], 'm-', lw=3, label='map origin x-axis')
        ax.set_aspect('equal')
        ax.grid(True, lw=0.3)
        ax.legend()
        ax.set_title('map frame (top view)')
        fig.savefig(os.path.join(a.out, 'topdown.png'), dpi=150)
        print('[save] topdown.png')
    except Exception as e:
        print('[warn] plot skipped: %s' % e)

if __name__ == '__main__':
    main()
