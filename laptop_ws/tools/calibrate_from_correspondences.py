#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from bag_utils import iter_msgs
import se3

def calibrate(points, pixels, K, D):
    points = np.ascontiguousarray(points, dtype=np.float64)
    pixels = np.ascontiguousarray(pixels, dtype=np.float64)
    if len(points) < 8 or not np.isfinite(points).all() or not np.isfinite(pixels).all():
        raise ValueError('At least eight finite correspondences are required')
    if np.linalg.matrix_rank(points - points.mean(axis=0)) < 3:
        raise ValueError('Use points on multiple surfaces at different depths')
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(points, pixels, K, D, iterationsCount=2000, reprojectionError=4.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers) < max(8, 0.65 * len(points)):
        raise ValueError('Calibration did not find sufficient geometric agreement')
    keep = inliers.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(points[keep], pixels[keep], K, D, rvec, tvec)
    T_color_lidar = se3.make_T(cv2.Rodrigues(rvec)[0], tvec)
    if np.any(se3.transform_points(T_color_lidar, points[keep])[:, 2] <= 0):
        raise ValueError('Calibration places inliers behind the camera')
    projected = cv2.projectPoints(points, rvec, tvec, K, D)[0].reshape(-1, 2)
    error = np.linalg.norm(projected - pixels, axis=1)
    if np.median(error[keep]) > 3:
        raise ValueError('Calibration reprojection error is too large')
    return se3.inv_T(T_color_lidar), error, keep

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bag', required=True, type=Path)
    parser.add_argument('--pairs', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--info-topic', default='/camera/camera/color/camera_info')
    args = parser.parse_args()
    _, _, info = next(iter_msgs(args.bag, [args.info_topic]))
    K = np.asarray(info.k, dtype=float).reshape(3, 3)
    D = np.asarray(info.d, dtype=float)
    if np.any(D) and info.distortion_model not in ('plumb_bob', 'rational_polynomial'):
        parser.error(f'Unsupported distortion model: {info.distortion_model}')
    samples = np.loadtxt(args.pairs, delimiter=',', skiprows=1, ndmin=2)
    if samples.shape[1] != 5:
        parser.error('Expected five columns x,y,z,u,v')
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        parser.error('Invalid colour intrinsics')
    if np.any(samples[:, 3:5] < 0) or np.any(samples[:, 3:5] >= [info.width, info.height]):
        parser.error('Pixels must be in the recorded colour image')
    T, error, keep = calibrate(samples[:, :3], samples[:, 3:5], K, D)
    pose = [*T[:3, 3], *se3.rot_to_quat(T[:3, :3])]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as stream:
        json.dump({'results': {'T_lidar_camera': pose}, 'inlier_rows': (keep + 2).tolist(), 'residual_pixels': error.tolist()}, stream, indent=2)
    print(f'{len(keep)}/{len(samples)} inliers, median {np.median(error[keep]):.2f} px -> {args.out}')

if __name__ == '__main__':
    main()
