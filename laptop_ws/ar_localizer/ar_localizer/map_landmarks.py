import cv2
import numpy as np

from . import se3

class MapLandmarkTracker:
    min_points = 24
    max_seed_age_ns = 3_000_000_000
    max_frame_gap_ns = 650_000_000

    def __init__(self, K):
        self.K = K
        self.reset()

    def reset(self):
        self.gray = None

    def seed(self, stamp, bgr, map_points, pixels):
        self.reset()
        _, indices = np.unique(np.floor(pixels / 24).astype(int), axis=0, return_index=True)
        indices = np.sort(indices)[:160]
        if len(indices) < self.min_points:
            return
        self.map_points = np.ascontiguousarray(map_points[indices], dtype=np.float64)
        self.pixels = np.ascontiguousarray(pixels[indices], dtype=np.float32).reshape(-1, 1, 2)
        self.gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self.seed_stamp = self.stamp = stamp

    def track(self, stamp, bgr):
        if self.gray is None or stamp <= self.stamp:
            return None
        if stamp - self.seed_stamp > self.max_seed_age_ns or stamp - self.stamp > self.max_frame_gap_ns:
            self.reset()
            return None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        points, forward, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.pixels, None)
        if points is None:
            self.reset()
            return None
        valid = forward.ravel().astype(bool) & np.isfinite(points).all(axis=(1, 2))
        points, old, map_points = points[valid], self.pixels[valid], self.map_points[valid]
        if len(points) < self.min_points:
            self.reset()
            return None
        back, backward, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, points, None)
        if back is None:
            self.reset()
            return None
        valid = backward.ravel().astype(bool) & (np.linalg.norm(back - old, axis=2).ravel() < 1.0)
        points, map_points = points[valid], map_points[valid]
        if len(points) < self.min_points:
            self.reset()
            return None
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(map_points, points, self.K, None, iterationsCount=60, reprojectionError=2.5, confidence=0.995, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers) < max(self.min_points, 0.65 * len(points)):
            self.reset()
            return None
        indices = inliers.ravel()
        map_points, points = map_points[indices], points[indices]
        if np.any(np.ptp(points[:, 0], axis=0) < np.asarray(gray.shape[::-1]) * 0.12):
            self.reset()
            return None
        rvec, tvec = cv2.solvePnPRefineLM(map_points, points, self.K, None, rvec, tvec)
        self.map_points, self.pixels, self.gray, self.stamp = map_points, points, gray, stamp
        return se3.inv_T(se3.make_T(cv2.Rodrigues(rvec)[0], tvec.ravel())), len(indices)
