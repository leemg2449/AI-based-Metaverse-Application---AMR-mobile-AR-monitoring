#!/usr/bin/env python3
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ar_localizer'))
import extrinsics_io
import se3
from bag_utils import rgbd_frames

class TrajInterp:
    def __init__(self, path):
        A = np.loadtxt(path, ndmin=2)
        if A.shape[0] < 2 or A.shape[1] != 8 or not np.isfinite(A).all():
            raise ValueError(f'Invalid trajectory: {path}')
        A = A[np.argsort(A[:, 0], kind='stable')]
        self.t = A[:, 0]
        self.p = A[:, 1:4]
        self.q = A[:, 4:8]

    def __call__(self, t, max_gap=0.25):
        if t < self.t[0] or t > self.t[-1]:
            return None
        i = int(np.searchsorted(self.t, t))
        if i < len(self.t) and self.t[i] == t:
            return se3.make_T(se3.quat_to_rot(self.q[i]), self.p[i])
        i = min(max(i, 1), len(self.t) - 1)
        t0, t1 = self.t[i - 1], self.t[i]
        if t1 - t0 > max_gap:
            return None
        a = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
        q0, q1 = self.q[i - 1], self.q[i]
        if np.dot(q0, q1) < 0:
            q1 = -q1
        q = (1 - a) * q0 + a * q1
        q /= np.linalg.norm(q)
        p = (1 - a) * self.p[i - 1] + a * self.p[i]
        return se3.make_T(se3.quat_to_rot(q), p)

def rot_angle_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--traj', default=os.path.expanduser('~/amr_ar_ws/data/map/traj_lidar_map.tum'))
    ap.add_argument('--out', default=os.path.expanduser('~/amr_ar_ws/data/vdb'))
    ap.add_argument('--retrieval', choices=['megaloc', 'superpoint_pool'], default='megaloc')
    ap.add_argument('--extrinsics', default=extrinsics_io.DEFAULT)
    ap.add_argument('--color-topic', default='/camera/camera/color/image_raw')
    ap.add_argument('--depth-topic', default='/camera/camera/aligned_depth_to_color/image_raw')
    ap.add_argument('--info-topic', default='/camera/camera/color/camera_info')
    ap.add_argument('--min-dist', type=float, default=0.25)
    ap.add_argument('--min-angle', type=float, default=10.0)
    ap.add_argument('--max-rot-speed', type=float, default=40.0)
    ap.add_argument('--min-sharpness', type=float, default=40.0)
    ap.add_argument('--max-depth', type=float, default=6.0)
    ap.add_argument('--max-kpts', type=int, default=2048)
    ap.add_argument('--time-offset', type=float, default=0.0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--skip-features', action='store_true')
    a = ap.parse_args()

    _, T_lidar_color, _ = extrinsics_io.current(a.extrinsics)
    if np.allclose(T_lidar_color, np.eye(4)):
        ap.error('T_lidar_color is missing. Run calib_to_yaml.py first.')
    traj = TrajInterp(a.traj)
    if os.path.exists(a.out) and os.listdir(a.out):
        ap.error(f'Output is not empty: {a.out}')
    if not a.skip_features:
        from ar_localizer.features import FeatureModels, points_at_keypoints
        fm = FeatureModels(device=a.device, max_kpts=a.max_kpts, retrieval=a.retrieval)

    for directory in ('images', 'depth', 'feats'):
        os.makedirs(os.path.join(a.out, directory), exist_ok=True)

    kfs = []
    last_T = None
    previous = None
    stats = dict(pairs=0, no_pose=0, blur=0, fast=0)
    t0 = time.time()
    for ct, cimg, dimg, K, D in rgbd_frames(a.bag, a.color_topic, a.depth_topic, a.info_topic):
        stats['pairs'] += 1
        T_map_lidar = traj(ct + a.time_offset)
        if T_map_lidar is None:
            stats['no_pose'] += 1
            continue
        T_mc = T_map_lidar @ T_lidar_color
        earlier = previous
        previous = ct, T_mc
        if earlier is not None and ct - earlier[0] > 1e-3:
            angular_speed = rot_angle_deg(earlier[1][:3, :3].T @ T_mc[:3, :3]) / (ct - earlier[0])
            if angular_speed > a.max_rot_speed:
                stats['fast'] += 1
                continue
        if last_T is not None:
            distance = np.linalg.norm(T_mc[:3, 3] - last_T[:3, 3])
            angle = rot_angle_deg(last_T[:3, :3].T @ T_mc[:3, :3])
            if distance < a.min_dist and angle < a.min_angle:
                continue
        gray = cv2.cvtColor(cimg, cv2.COLOR_BGR2GRAY)
        sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
        if sharp < a.min_sharpness:
            stats['blur'] += 1
            continue
        name = f'{len(kfs):06d}'
        if not cv2.imwrite(os.path.join(a.out, 'images', name + '.jpg'), cimg, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f'Cannot write RGB keyframe {name}')
        if not cv2.imwrite(os.path.join(a.out, 'depth', name + '.png'), dimg):
            raise OSError(f'Cannot write depth keyframe {name}')
        kfs.append({'name': name, 'stamp': ct, 'T_map_color': T_mc.tolist(), 'sharpness': float(sharp)})
        last_T = T_mc

    print(f'[pass1] {len(kfs)} keyframes, {time.time() - t0:.0f} s, {stats}')
    if not kfs:
        raise SystemExit('No keyframes. Check RGB/depth synchronization and trajectory coverage.')
    size = cimg.shape[1], cimg.shape[0]
    if a.skip_features:
        with open(os.path.join(a.out, 'meta_pass1.json'), 'w') as f:
            json.dump({'K': K.tolist(), 'D': D.tolist(), 'width': size[0], 'height': size[1], 'keyframes': kfs}, f)
        print('[done] pass 1 only (--skip-features)')
        return

    gdesc = []
    n3d = []
    t0 = time.time()
    for i, kf in enumerate(kfs):
        img = cv2.imread(os.path.join(a.out, 'images', kf['name'] + '.jpg'))
        dep = cv2.imread(os.path.join(a.out, 'depth', kf['name'] + '.png'), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        f = fm.extract(img)
        kp = f['keypoints'][0].cpu().numpy().astype(np.float32)
        sc = f['keypoint_scores'][0].cpu().numpy().astype(np.float16)
        de = f['descriptors'][0].cpu().numpy().astype(np.float16)
        points = points_at_keypoints(dep, kp, K, D, a.max_depth)
        mapped = se3.transform_points(np.array(kf['T_map_color']), points).astype(np.float32)
        np.savez(os.path.join(a.out, 'feats', kf['name'] + '.npz'), kpts=kp, scores=sc, desc=de, pts3d=mapped)
        gdesc.append(fm.global_desc(img, f).cpu().numpy().astype(np.float16))
        n3d.append(int(np.isfinite(points[:, 2]).sum()))
        kf['n_kpts'], kf['n_3d'] = int(len(kp)), n3d[-1]
        if i % 50 == 0:
            print('  feats %d/%d  kpts=%d  with depth=%d' % (i, len(kfs), len(kp), n3d[-1]))
    if not any(n3d):
        raise SystemExit('No features with valid depth. Check the aligned depth stream.')
    np.save(os.path.join(a.out, 'global_desc.npy'), np.stack(gdesc))
    meta = {'K': K.tolist(), 'D': D.tolist(), 'width': size[0], 'height': size[1], 'max_kpts': a.max_kpts, 'coordinate_frame': 'map', 'retrieval': a.retrieval, 'keyframes': kfs, 'bag': os.path.abspath(a.bag), 'traj': os.path.abspath(a.traj)}
    with open(os.path.join(a.out, 'meta.json'), 'w') as f:
        json.dump(meta, f)
    print('[pass2] features for %d keyframes in %.0fs, median 3D keypoints/keyframe = %d' % (len(kfs), time.time() - t0, int(np.median(n3d))))
    print('[done] DB -> %s' % a.out)

if __name__ == '__main__':
    main()
