import math
from collections import deque
from typing import NamedTuple

import numpy as np

from . import se3

class RigMeasurement(NamedTuple):
    camera_stamp_ns: int
    xy_error_m: float
    yaw_error_deg: float
    lidar_dt_ms: float
    camera_forward_m: float

class MountedPoseComparison:
    max_pair_gap_ns = 80_000_000
    max_display_age_ns = 800_000_000

    def __init__(self, T_base_lidar, T_lidar_color):
        T_base_color = T_base_lidar @ T_lidar_color
        self.T_color_base = se3.inv_T(T_base_color)
        self.lidar_forward_m = T_base_lidar[0, 3]
        self.expected_camera_forward_m = T_base_color[0, 3] - self.lidar_forward_m
        self.camera_poses = deque(maxlen=90)
        self.reset()

    def reset(self):
        self.camera_poses.clear()
        self.last_lidar_stamp = -1
        self.latest = None

    def add_camera_pose(self, stamp_ns, T_map_camera):
        self.camera_poses.append((stamp_ns, T_map_camera))

    def pair(self, lidar_sample):
        if lidar_sample is None or not self.camera_poses:
            return None
        lidar_stamp, pose = lidar_sample
        if(lidar_stamp <= self.last_lidar_stamp or self.camera_poses[-1][0] - lidar_stamp > self.max_display_age_ns):
            return None
        camera_stamp, T_map_camera = min(self.camera_poses, key=lambda sample: abs(sample[0] - lidar_stamp))
        if abs(camera_stamp - lidar_stamp) > self.max_pair_gap_ns:
            return None

        T_visual_base = T_map_camera @ self.T_color_base
        lidar_xy = np.array([pose['x'], pose['y']])
        yaw = pose['yaw']
        xy_error = float(np.linalg.norm(T_visual_base[:2, 3] - lidar_xy))
        yaw_error = math.degrees(se3.yaw_of(T_visual_base) - yaw)
        forward_xy = [math.cos(yaw), math.sin(yaw)]
        camera_forward = float(np.dot(forward_xy, T_map_camera[:2, 3] - lidar_xy) - self.lidar_forward_m)
        self.last_lidar_stamp = lidar_stamp
        self.latest = RigMeasurement(camera_stamp, xy_error, abs(math.remainder(yaw_error, 360.0)), (lidar_stamp - camera_stamp) * 1e-6, camera_forward)
        return self.latest

    def current(self, stamp_ns):
        if self.latest is not None and stamp_ns - self.latest.camera_stamp_ns <= self.max_display_age_ns:
            return self.latest
        return None
