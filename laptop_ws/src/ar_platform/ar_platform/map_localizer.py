import json
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, String
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

import small_gicp

from . import se3
from .cloud_utils import cloud_to_xyz, voxel_downsample

def _pose_to_T(p):
    q = [p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
    return se3.make_T(se3.quat_to_rot(q), [p.position.x, p.position.y, p.position.z])

def _tf_to_T(tf):
    q = [tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w]
    return se3.make_T(se3.quat_to_rot(q), [tf.translation.x, tf.translation.y, tf.translation.z])

def _planarize(T):
    return se3.planar_T(T[0, 3], T[1, 3], se3.yaw_of(T), 0.0)

class MapLocalizer(Node):
    def __init__(self):
        super().__init__('map_localizer')
        p = self.declare_parameter
        p('map_npy', '')
        p('extrinsics_yaml', '')
        p('cloud_topic', '/ouster/points')
        p('map_frame', 'map')
        p('odom_frame', 'odom')
        p('base_frame', 'base_link')
        p('tf_mode', 'map_base')
        p('planar', True)
        p('map_voxel', 0.15)
        p('scan_voxel', 0.25)
        p('min_range', 0.6)
        p('max_range', 40.0)
        p('max_corr', 1.0)
        p('init_corr', 2.5)
        p('min_inlier_ratio', 0.45)
        p('max_jump', 0.6)
        p('num_threads', 4)
        p('self_box', [-0.6, 0.6, -0.5, 0.5, -0.1, 1.8])
        p('init_x', 0.0)
        p('init_y', 0.0)
        p('init_yaw_deg', 0.0)
        g = lambda n: self.get_parameter(n).value

        ext = se3.load_extrinsics(g('extrinsics_yaml'))
        self.T_base_lidar = ext['T_base_lidar']
        self.map_frame, self.odom_frame, self.base_frame = g('map_frame'), g('odom_frame'), g('base_frame')
        self.tf_mode, self.planar = g('tf_mode'), bool(g('planar'))
        self.scan_voxel, self.nt = float(g('scan_voxel')), int(g('num_threads'))
        self.min_r, self.max_r = float(g('min_range')), float(g('max_range'))
        self.max_corr, self.init_corr = float(g('max_corr')), float(g('init_corr'))
        self.min_ratio, self.max_jump = float(g('min_inlier_ratio')), float(g('max_jump'))
        self.box = [float(v) for v in g('self_box')]

        t0 = time.time()
        pts = np.load(g('map_npy')).astype(np.float64)
        self.target, self.target_tree = small_gicp.preprocess_points(pts, downsampling_resolution=float(g('map_voxel')), num_threads=self.nt)
        self.get_logger().info('map loaded: %d pts -> preprocessed in %.1fs' % (len(pts), time.time() - t0))

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_map = self.create_publisher(PointCloud2, '/localization/map_cloud', latched)
        vis = voxel_downsample(pts.astype(np.float32), 0.1)
        hdr = Header(frame_id=self.map_frame)
        hdr.stamp = self.get_clock().now().to_msg()
        self.pub_map.publish(point_cloud2.create_cloud_xyz32(hdr, vis.tolist()))

        self.pub_pose = self.create_publisher(PoseStamped, '/localization/pose', 10)
        self.pub_status = self.create_publisher(String, '/localization/status', 10)
        self.tfb = TransformBroadcaster(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.T_last = se3.planar_T(float(g('init_x')), float(g('init_y')), math.radians(float(g('init_yaw_deg'))))
        self.T_prev = self.T_last.copy()
        self.t_last = None
        self.t_prev = None
        self.reinit = True
        self.fails = 0

        self.create_subscription(PointCloud2, g('cloud_topic'), self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self.on_initialpose, 10)
        self.get_logger().info('waiting for %s ... (initial pose x=%.2f y=%.2f yaw=%.1fdeg)' % (g('cloud_topic'), g('init_x'), g('init_y'), g('init_yaw_deg')))

    def on_initialpose(self, msg):
        T = _planarize(_pose_to_T(msg.pose.pose))
        self.T_last, self.T_prev = T, T.copy()
        self.t_last = self.t_prev = None
        self.reinit = True
        self.get_logger().info('initial pose set: x=%.2f y=%.2f yaw=%.1fdeg' % (T[0, 3], T[1, 3], math.degrees(se3.yaw_of(T))))

    def _predict(self, stamp):
        if self.t_last is None or self.t_prev is None:
            return self.T_last.copy()
        dt_prev = self.t_last - self.t_prev
        dt_now = stamp - self.t_last
        delta = se3.inv_T(self.T_prev) @ self.T_last
        if dt_prev <= 0 or not (0.5 < dt_now / dt_prev < 2.0):
            return self.T_last.copy()
        return self.T_last @ delta

    def on_cloud(self, msg):
        t_start = time.time()
        stamp = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        P = cloud_to_xyz(msg)
        r = np.linalg.norm(P, axis=1)
        P = P[(r > self.min_r) & (r < self.max_r)]
        P = se3.transform_points(self.T_base_lidar, P.astype(np.float64))
        b = self.box
        inside = ((P[:, 0] > b[0]) & (P[:, 0] < b[1]) & (P[:, 1] > b[2]) & (P[:, 1] < b[3]) & (P[:, 2] > b[4]) & (P[:, 2] < b[5]))
        P = P[~inside]
        if len(P) < 300:
            self.get_logger().warn('too few points after filtering: %d' % len(P), throttle_duration_sec=2.0)
            return

        src, _ = small_gicp.preprocess_points(P, downsampling_resolution=self.scan_voxel, num_threads=self.nt)
        T_pred = self._predict(stamp)
        corr = self.init_corr if self.reinit else self.max_corr
        res = small_gicp.align(self.target, src, self.target_tree, init_T_target_source=T_pred, registration_type='GICP', max_correspondence_distance=corr, num_threads=self.nt)
        if self.reinit:
            res = small_gicp.align(self.target, src, self.target_tree, init_T_target_source=res.T_target_source, registration_type='GICP', max_correspondence_distance=self.max_corr, num_threads=self.nt)
        T = np.array(res.T_target_source)
        if self.planar:
            T = _planarize(T)
        try:
            n_src = src.size()
        except Exception:
            n_src = len(src.points())
        ratio = float(res.num_inliers) / max(1, n_src)
        jump = float(np.linalg.norm(T[:2, 3] - T_pred[:2, 3]))
        ok = bool(res.converged) and ratio >= self.min_ratio and (self.reinit or jump < self.max_jump)
        if ok:
            self.fails = 0
            self.reinit = False
        else:
            self.fails += 1
            T = T_pred
            if self.fails > 20:
                self.reinit = True
        self.T_prev, self.T_last = self.T_last, T
        self.t_prev, self.t_last = self.t_last, stamp

        self._publish(msg.header.stamp, T)
        st = {'ok': ok, 'inlier_ratio': round(ratio, 3), 'error': float(res.error), 'jump_m': round(jump, 3), 'fails': self.fails, 'n_src': int(n_src), 'time_ms': round((time.time() - t_start) * 1000.0, 1)}
        self.pub_status.publish(String(data=json.dumps(st)))
        if not ok:
            self.get_logger().warn('registration rejected: %s' % st, throttle_duration_sec=1.0)

    def _publish(self, stamp_msg, T):
        t, q = se3.T_to_pose_msg_fields(T)
        ps = PoseStamped()
        ps.header.stamp = stamp_msg
        ps.header.frame_id = self.map_frame
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = [float(v) for v in t]
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = [float(v) for v in q]
        self.pub_pose.publish(ps)

        if self.tf_mode == 'none':
            return
        T_out, child = T, self.base_frame
        if self.tf_mode == 'map_odom':
            try:
                tf = self.tf_buffer.lookup_transform(self.odom_frame, self.base_frame, Time.from_msg(stamp_msg), timeout=Duration(seconds=0.05))
                T_out = T @ se3.inv_T(_tf_to_T(tf.transform))
                child = self.odom_frame
            except Exception as e:
                self.get_logger().warn('odom->base TF not available: %s' % e, throttle_duration_sec=2.0)
                return
        t, q = se3.T_to_pose_msg_fields(T_out)
        ts = TransformStamped()
        ts.header.stamp = stamp_msg
        ts.header.frame_id = self.map_frame
        ts.child_frame_id = child
        ts.transform.translation.x, ts.transform.translation.y, ts.transform.translation.z = [float(v) for v in t]
        ts.transform.rotation.x, ts.transform.rotation.y, ts.transform.rotation.z, ts.transform.rotation.w = [float(v) for v in q]
        self.tfb.sendTransform(ts)

def main():
    rclpy.init()
    node = MapLocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__':
    main()
