import math
import queue
import threading
import time
import traceback

import cv2
import numpy as np

from . import se3
from .occlusion import OcclusionTester
from .overlay import GREEN, GREY, YELLOW, Overlay

DEMO_HUD = [('SIMULATED ROBOT', YELLOW), ('H reverse   R reselect   A realign   1/2/3 status', GREY)]

def floor_frame(points, rng):
    if len(points) < 100:
        return None
    triplets = points[rng.integers(len(points), size=(80, 3))]
    normals = np.cross(triplets[:, 1] - triplets[:, 0], triplets[:, 2] - triplets[:, 0])
    length = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(length[:, None], 1e-9)
    normals[normals[:, 1] > 0] *= -1
    offsets = -np.einsum('ij,ij->i', normals, triplets[:, 0])
    plausible = (length > 1e-5) & (normals[:, 1] < -0.55) & (offsets > 0.25) & (offsets < 2.2)
    if not np.any(plausible):
        return None
    distance = np.einsum('ij,kj->ik', points, normals[plausible]) + offsets[plausible]
    support = np.abs(distance) < 0.04
    best = support[:, int(np.argmax(support.sum(axis=0)))]
    if best.sum() < max(80, 0.20 * len(points)):
        return None

    floor = points[best]
    center = floor.mean(axis=0)
    centered = floor - center
    _, axes = np.linalg.eigh(centered.T @ centered)
    up = axes[:, 0]
    if up[1] > 0:
        up = -up
    height = -float(up @ center)
    if up[1] >= -0.55 or not 0.25 < height < 2.2:
        return None
    forward = np.array([0., 0., 1.]) - up * up[2]
    forward /= np.linalg.norm(forward)
    return se3.make_T(np.stack((forward, np.cross(up, forward), up)), (0., 0., height))

class DepthRobotDetector:
    def __init__(self, K_depth, size, robot):
        self.robot = robot
        width, height = size
        v, u = np.mgrid[:height:4, :width:4]
        self.rays = np.stack(((u - K_depth[0, 2]) / K_depth[0, 0], (v - K_depth[1, 2]) / K_depth[1, 1], np.ones_like(u)), axis=-1).astype(np.float32)
        self.floor_samples = (v >= height * 0.54) & (v % 8 == 0) & (u % 8 == 0)
        self.rng = np.random.default_rng(12)
        self.target = None

    def detect(self, depth, scale):
        if depth is None or depth[::4, ::4].shape != self.rays.shape[:2]:
            return None, None
        meters = depth[::4, ::4].astype(np.float32) * scale
        valid = (meters >= 0.4) & (meters <= 5.5)
        points = self.rays * meters[..., None]
        T_floor_depth = floor_frame(points[self.floor_samples & valid], self.rng)
        if T_floor_depth is None:
            return None, None
        return T_floor_depth, self._find_candidate(se3.transform_points(T_floor_depth, points[valid]))

    def _find_candidate(self, points):
        L, W, H = (self.robot[key] for key in ('length', 'width', 'height'))
        x, y, z = points.T
        points = points[(x > 0.28) & (x < 5.5) & (np.abs(y) < 3.6) & (z > 0.07) & (z < H + 0.18)]
        if len(points) < 40:
            return None
        xy = points[:, :2]
        cells = np.floor(xy / 0.045).astype(np.int32)
        cells -= cells.min(axis=0)
        grid_w, grid_h = cells.max(axis=0) + 1
        raster = np.zeros((grid_h, grid_w), dtype=np.uint8)
        col, row = cells.T
        raster[row, col] = 1
        raster = cv2.dilate(raster, np.ones((3, 3), np.uint8))
        _, labels = cv2.connectedComponents(raster)
        indices = labels[row, col]
        candidates = []
        for label in np.flatnonzero(np.bincount(indices) >= 40):
            region = points[indices == label]
            if np.quantile(region[:, 2], 0.9) < 0.17:
                continue
            region_xy = np.ascontiguousarray(region[:, :2], dtype=np.float32)
            center, (a, b), angle = cv2.minAreaRect(region_xy)
            long, short = max(a, b), min(a, b)
            if not (0.45 * L <= long <= 1.6 * L and 0.30 * W <= short <= 1.6 * W):
                continue
            if min(a, b) / max(a, b) < 0.22:
                continue
            yaw = math.radians(angle + (90 if b > a else 0))
            direction = np.array([math.cos(yaw), math.sin(yaw)])
            if np.dot(center, direction) < 0:
                yaw += math.pi
            yaw = math.remainder(yaw, 2.0 * math.pi)
            score = abs(center[1]) / max(center[0], 0.4) + 0.15 * center[0] + 0.35 * abs(long - L)
            if self.target is not None:
                distance = float(np.linalg.norm(center - self.target[0]))
                if distance > 0.65:
                    continue
                score = distance
                if math.cos(yaw - self.target[1]) < 0.0:
                    yaw = math.remainder(yaw + math.pi, 2.0 * math.pi)
            candidates.append((score, np.asarray(center), yaw))
        if not candidates:
            return None
        _, center, yaw = min(candidates, key=lambda candidate: candidate[0])
        self.target = center, yaw
        return self.target

def simulated_route(candidate, robot, reversed_heading, mode, now):
    center, yaw = candidate
    yaw += math.pi if reversed_heading else 0.0
    T = se3.planar_T(*center, yaw)
    distance = np.linspace(0.0, 2.8, 57)
    waypoints = np.column_stack((distance + robot['length'] / 2 + 0.06, 0.065 * distance ** 2, np.zeros_like(distance)))
    path = se3.transform_points(T, waypoints)[:, :2]
    state, speed, lateral = (('Navigating', 0.32, 0.04), ('Paused', 0.0, 0.14), ('Attention', 0.0, 0.28))[mode]
    projected = center + lateral * T[:2, 1]
    data = {'name': 'DEMO ROBOT', 'state': state, 'stamp': now, 'battery': 78.0, 'simulated': True, 'pose': {'x': float(center[0]), 'y': float(center[1]), 'yaw': yaw}, 'vel': {'v': speed, 'w': 0.0}, 'track': {'idx': 0, 'lat_err': lateral, 'head_err': math.radians(3), 'progress': 0.35, 'remaining': 2.8, 'proj': projected, 'target': path[12]}}
    return data, path

class DemoRenderer(threading.Thread):
    def __init__(self, rig, cfg, robot):
        super().__init__(daemon=True)
        self.rig = rig
        self.robot = robot
        self.detector = DepthRobotDetector(rig.K_depth, rig.size, robot)
        self.occlusion = OcclusionTester(np.empty((0, 3)), rig.K_color, rig.size, cfg['occlusion'], 'numpy')
        self.overlay = Overlay(cfg['overlay'], robot)
        self.stop_requested = threading.Event()
        self.reset_target = threading.Event()
        self.frames = queue.Queue(maxsize=1)
        self.latest = None
        self.error = None
        self.controls = False, 0

    def submit(self, item, hud):
        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass
        self.frames.put_nowait((item, hud))

    def run(self):
        try:
            self.render_frames()
        except Exception as exc:
            self.error = str(exc)
            traceback.print_exc()

    def render_frames(self):
        rig = self.rig
        T_floor_depth, candidate, next_detection = None, None, 0.0
        last_depth, last_depth_at = None, 0.0
        while not self.stop_requested.is_set():
            try:
                item, hud = self.frames.get(timeout=0.1)
            except queue.Empty:
                continue
            now = time.monotonic()
            hud = [*DEMO_HUD, *hud]
            if item['depth'] is not None:
                last_depth, last_depth_at = item['depth'], now
            if item['color'] is None:
                continue
            _, bgr = item['color']
            image = bgr.copy()
            depth = last_depth if now - last_depth_at < 0.35 else None
            if self.reset_target.is_set():
                self.detector.target = None
                self.reset_target.clear()
                candidate, next_detection = None, 0.0
            if now >= next_detection and depth is not None:
                T_floor_depth, candidate = self.detector.detect(depth, rig.depth_scale)
                next_detection = now + 0.12
            if depth is None:
                self.overlay.draw(image, None, None, None, None, [*hud, ('Waiting for RealSense depth', GREY)])
            elif T_floor_depth is None or candidate is None:
                hint = ('Tilt the camera down so the floor is visible' if T_floor_depth is None else 'Looking for a robot-sized object on the floor')
                self.overlay.draw(image, None, None, None, None, [*hud, (hint, GREY)])
            else:
                reverse, mode = self.controls
                state, route = simulated_route(candidate, self.robot, reverse, mode, now)
                T_floor_color = T_floor_depth @ rig.T_depth_color
                self.occlusion.set_live(depth, rig.depth_scale, rig.K_depth, rig.T_depth_color, T_floor_color)
                self.overlay.draw(image, T_floor_color, self.occlusion, state, route, [*hud, ('Depth candidate found', GREEN)])
            self.latest = now, image
