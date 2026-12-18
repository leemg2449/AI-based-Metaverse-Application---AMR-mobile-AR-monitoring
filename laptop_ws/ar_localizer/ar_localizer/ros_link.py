import json
import math
import threading
import time
from collections import deque

import numpy as np

PATROL_POSE_TOPIC = '/ar/patrol_pose'

def patrol_pose_at(samples, stamp_ns):
    nearest_stamp, nearest_pose = min(samples, key=lambda sample: abs(sample[0] - stamp_ns))
    skew_ms = (stamp_ns - nearest_stamp) / 1e6
    if stamp_ns == nearest_stamp:
        return nearest_pose, 'matched'

    pair = next(((a, b) for a, b in zip(samples, samples[1:]) if a[0] <= stamp_ns <= b[0]), None)
    mode = 'interp'
    if pair is None and len(samples) >= 2 and 0 < stamp_ns - samples[-1][0] <= 220_000_000:
        pair = samples[-2:]
        mode = 'predict'
    if pair is None or not 0 < pair[1][0] - pair[0][0] <= 500_000_000:
        return nearest_pose, f'hold {skew_ms:+.0f} ms'

    (ta, a), (tb, b) = pair
    u = (stamp_ns - ta) / (tb - ta)
    yaw_delta = math.remainder(b['yaw'] - a['yaw'], 2 * math.pi)
    pose = {axis: a[axis] + u * (b[axis] - a[axis]) for axis in ('x', 'y')}
    pose['yaw'] = math.remainder(a['yaw'] + u * yaw_delta, 2 * math.pi)
    return pose, f'{mode} {skew_ms:+.0f} ms'

class RosLink:
    def __init__(self, cfg, mounted=False, rgbd_cloud=None, camera_view=False, patrol=None, raw_streams=None, preview_fps=20.0):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.state = None
        self.state_rx = None
        self.path_xy = None
        self.mounted = mounted
        self.pending_poses = {}
        self.rgbd_cloud = rgbd_cloud
        self.pending_rgbd = None
        self.camera_view = camera_view
        self.preview_period = 1.0 / preview_fps
        self.patrol = patrol
        self.patrol_poses = deque(maxlen=8)
        self.raw_streams = raw_streams
        self.pending_view = None
        self.commands = deque(maxlen=8)
        self.stop_requested = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_requested.set()
        self.thread.join()

    def _run(self):
        import rclpy
        from builtin_interfaces.msg import Time
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Path
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import String
        rclpy.init()
        node = rclpy.create_node('ar_localizer_link')
        if self.patrol is None:
            node.create_subscription(String, self.cfg['state_topic'], self._on_state, 10)
            node.create_subscription(Path, self.cfg['path_topic'], self._on_path, 2)
        else:
            from kitech_patrol_interfaces.msg import PatrolStatus
            topic = self.cfg.get('patrol_topic', '/kitech/patrol/ar_status')
            node.create_subscription(PatrolStatus, topic, self._on_patrol, qos_profile_sensor_data)
            node.get_logger().info(f'Subscribed to {topic} (Best Effort, Volatile)')
        pose_publishers = {'camera': node.create_publisher(PoseStamped, self.cfg.get('camera_pose_topic', '/localization/camera_pose'), 10)}
        if self.mounted:
            pose_publishers['base'] = node.create_publisher(PoseStamped, '/localization/visual_base_pose', 10)
        if self.patrol is not None:
            pose_publishers['patrol'] = node.create_publisher(PoseStamped, PATROL_POSE_TOPIC, 10)
        rgbd_publisher = None
        if self.rgbd_cloud is not None:
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            rgbd_publisher = node.create_publisher(PointCloud2, '/ar/camera_rgbd_cloud', qos)
        if self.camera_view:
            from rviz_2d_overlay_msgs.msg import OverlayText
            from sensor_msgs.msg import CompressedImage, Image
            from .rviz_hud import (COMMAND_TOPIC, COMPRESSED_IMAGE_TOPIC, HUD_TOPIC, IMAGE_TOPIC, build_compressed_image, build_image, build_status)
            view_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            image_pub = node.create_publisher(Image, IMAGE_TOPIC, view_qos)
            compressed_pub = node.create_publisher(CompressedImage, COMPRESSED_IMAGE_TOPIC, view_qos)
            hud_pub = node.create_publisher(OverlayText, HUD_TOPIC, view_qos)
            node.create_subscription(String, COMMAND_TOPIC, self._on_command, 10)
        next_hud = 0.0
        next_jpeg = 0.0

        def capture_stamp(stamp_ns):
            if stamp_ns is None:
                return node.get_clock().now().to_msg()
            sec, nanosec = divmod(stamp_ns, 10**9)
            return Time(sec=sec, nanosec=nanosec)

        def publish_pending():
            nonlocal next_hud, next_jpeg
            with self.lock:
                poses, self.pending_poses = self.pending_poses, {}
                rgbd, self.pending_rgbd = self.pending_rgbd, None
                view, self.pending_view = self.pending_view, None
            for name, (position, orientation, stamp_ns) in poses.items():
                msg = PoseStamped()
                msg.header.frame_id = 'map'
                msg.header.stamp = capture_stamp(stamp_ns)
                msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = position
                msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = orientation
                pose_publishers[name].publish(msg)
            if rgbd_publisher is not None and rgbd is not None and rgbd_publisher.get_subscription_count():
                cloud = self.rgbd_cloud.message(*rgbd)
                if cloud is not None:
                    rgbd_publisher.publish(cloud)
            if self.camera_view and view is not None:
                frame, hud, stamp_ns = view
                now = time.monotonic()
                stamp = capture_stamp(stamp_ns)
                if image_pub.get_subscription_count():
                    image = build_image(frame)
                    image.header.stamp = stamp
                    image_pub.publish(image)
                if (self.preview_period <= 0.05 or now >= next_jpeg) and compressed_pub.get_subscription_count():
                    image = build_compressed_image(frame)
                    if image is not None:
                        image.header.stamp = stamp
                        compressed_pub.publish(image)
                    next_jpeg = now + self.preview_period
                if now >= next_hud and hud_pub.get_subscription_count():
                    hud_pub.publish(build_status(hud))
                    next_hud = now + 0.20

        node.create_timer(0.05, publish_pending)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        try:
            if self.raw_streams is not None:
                self.raw_streams.start(node)
            while rclpy.ok() and not self.stop_requested.is_set():
                executor.spin_once(timeout_sec=0.1)
        finally:
            if self.raw_streams is not None:
                self.raw_streams.stop()
            executor.shutdown()
            node.destroy_node()
            rclpy.try_shutdown()

    def set_camera_pose(self, position, orientation, base=False, stamp_ns=None):
        with self.lock:
            self.pending_poses['base' if base else 'camera'] = (tuple(map(float, position)), tuple(map(float, orientation)), stamp_ns)

    def set_rgbd_frame(self, stamp_ns, depth, bgr, T_map_depth, T_color_depth):
        with self.lock:
            self.pending_rgbd = stamp_ns, depth, bgr, T_map_depth, T_color_depth

    def clear_rgbd(self, stamp_ns):
        self.set_rgbd_frame(stamp_ns, None, None, None, None)

    def set_camera_view(self, frame, hud, stamp_ns=None):
        with self.lock:
            self.pending_view = frame, hud, stamp_ns

    def _on_command(self, msg):
        with self.lock:
            self.commands.append(msg.data)

    def get_camera_command(self):
        with self.lock:
            return self.commands.popleft() if self.commands else None

    def _on_state(self, msg):
        try:
            s = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.state, self.state_rx = s, time.monotonic()

    def _on_patrol(self, msg):
        try:
            state, route = self.patrol.convert(msg)
        except ValueError as error:
            print(f'[patrol] {error}', flush=True)
            return
        with self.lock:
            self.state, self.state_rx, self.path_xy = state, time.monotonic(), route
            pose = state['pose']
            if pose is not None:
                half_yaw = pose['yaw'] / 2.0
                stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
                position = (pose['x'], pose['y'], 0.0)
                orientation = (0.0, 0.0, math.sin(half_yaw), math.cos(half_yaw))
                self.pending_poses['patrol'] = position, orientation, stamp
                if abs(time.time_ns() - stamp) > 1_000_000_000:
                    self.patrol_poses.clear()
                elif not self.patrol_poses or stamp > self.patrol_poses[-1][0]:
                    self.patrol_poses.append((stamp, pose))
            else:
                self.pending_poses.pop('patrol', None)
                self.patrol_poses.clear()

    def mounted_robot_pose(self):
        with self.lock:
            sample, received = self.state, self.state_rx
        if(sample is None or time.monotonic() - received > self.cfg.get('stale_s', 1.0) or not (sample.get('loc') or {}).get('ok')):
            return None
        return int(round(sample['stamp'] * 1e9)), sample['pose']

    def _on_path(self, msg):
        xy = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])
        with self.lock:
            self.path_xy = xy if len(xy) > 1 else None

    def get(self, frame_stamp_ns=None):
        with self.lock:
            s, rx, path = self.state, self.state_rx, self.path_xy
            samples = tuple(self.patrol_poses) if frame_stamp_ns is not None else ()
        if s is None:
            return None, path, None
        age = time.monotonic() - rx
        if age > self.cfg.get('stale_s', 1.0):
            return None, None if self.patrol is not None else path, age
        if self.patrol is not None and s['pose'] is not None and frame_stamp_ns is not None:
            if samples and abs(time.time_ns() - frame_stamp_ns) <= 1_000_000_000:
                pose, sync = patrol_pose_at(samples, frame_stamp_ns)
                s = dict(s, pose=pose, pose_sync=sync)
            else:
                s = dict(s, pose_sync='clock unavailable')
        if self.patrol is None and self.cfg.get('extrapolate', True):
            dt = time.time() - s['stamp']
            if 0.0 < dt < 0.3:
                s = json.loads(json.dumps(s))
                v, w = s['vel']['v'], s['vel']['w']
                yaw = s['pose']['yaw']
                s['pose']['x'] += v * dt * math.cos(yaw)
                s['pose']['y'] += v * dt * math.sin(yaw)
                s['pose']['yaw'] = yaw + w * dt
        return s, path, age
