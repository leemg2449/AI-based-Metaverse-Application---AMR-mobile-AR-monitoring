#!/usr/bin/env python3
import argparse
import math

import numpy as np

import extrinsics_io
import se3
from bag_utils import cloud_xyz, iter_msgs

def fit_plane_ransac(P, iters=800, thr=0.02, seed=0):
    rng = np.random.default_rng(seed)
    best, best_cnt = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n /= nn
        if abs(n[2]) < math.cos(math.radians(15)):
            continue
        d = -n @ a
        cnt = int((np.abs(P @ n + d) < thr).sum())
        if cnt > best_cnt:
            best, best_cnt = (n, d), cnt
    if best is None or best_cnt < max(30, 0.05 * len(P)):
        raise ValueError('no dominant near-horizontal floor plane in the first scans')
    n, d = best
    inl = P[np.abs(P @ n + d) < thr]
    c = inl.mean(0)
    _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
    n = vt[-1]
    d = -n @ c
    if n[2] < 0:
        n, d = -n, -d
    rms = float(np.sqrt(np.mean((inl @ n + d) ** 2)))
    return n, d, len(inl), rms

def rot_a_to_b(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(a @ b)
    if s < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--topic', default='/ouster/points')
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--x', type=float)
    ap.add_argument('--y', type=float)
    ap.add_argument('--yaw-deg', type=float)
    ap.add_argument('--max-range', type=float, default=8.0)
    ap.add_argument('--extrinsics', default=extrinsics_io.DEFAULT)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    T_base_lidar, T_lc, robot = extrinsics_io.current(a.extrinsics)
    x = T_base_lidar[0, 3] if a.x is None else a.x
    y = T_base_lidar[1, 3] if a.y is None else a.y
    yaw_deg = math.degrees(se3.yaw_of(T_base_lidar)) if a.yaw_deg is None else a.yaw_deg
    clouds = []
    for _, _, msg in iter_msgs(a.bag, [a.topic]):
        if msg.header.frame_id.lstrip('/') != 'os_sensor':
            raise SystemExit(f'Expected os_sensor, got {msg.header.frame_id}')
        clouds.append(cloud_xyz(msg))
        if len(clouds) >= a.n:
            break
    if len(clouds) < a.n or a.n < 1:
        raise SystemExit(f'Need {a.n} stationary scans, found {len(clouds)}')
    P = np.concatenate(clouds)
    hr = np.linalg.norm(P[:, :2], axis=1)
    cand = P[(hr > 0.8) & (hr < a.max_range) & (P[:, 2] < -0.12)]
    print('[info] %d scans, %d candidate floor points' % (len(clouds), len(cand)))
    if len(cand) < 30:
        raise SystemExit('Too few candidate floor points')
    if len(cand) > 50000:
        cand = cand[np.random.default_rng(0).choice(len(cand), 50000, replace=False)]
    n, d, n_inl, rms = fit_plane_ransac(cand)
    h = d
    tilt = math.degrees(math.acos(min(1.0, abs(n[2]))))
    print('[floor] normal(lidar)=%s  height=%.4f m  inliers=%d  rms=%.4f m  tilt=%.2f deg' % (np.round(n, 4), h, n_inl, rms, tilt))
    if tilt > 10:
        print('[warn] tilt > 10 deg: is the LiDAR mounted upright? check the floor fit.')

    R_tilt = rot_a_to_b(n, np.array([0.0, 0.0, 1.0]))
    R = se3.rpy_to_rot(0.0, 0.0, math.radians(yaw_deg)) @ R_tilt
    T = se3.make_T(R, [x, y, h])
    roll, pitch, yaw = se3.rot_to_rpy(R)
    print('[result] T_base_lidar xyz=(%.3f, %.3f, %.3f) rpy_deg=(%.2f, %.2f, %.2f)' % (x, y, h, math.degrees(roll), math.degrees(pitch), math.degrees(yaw)))
    zb = se3.transform_points(T, cand[np.abs(cand @ n + d) < 0.02])[:, 2]
    print('[check] floor z in base_link: mean=%.4f std=%.4f (should be ~0)' % (zb.mean(), zb.std()))
    if a.dry_run:
        return
    extrinsics_io.save(T, T_lc, robot, a.extrinsics)

if __name__ == '__main__':
    main()
