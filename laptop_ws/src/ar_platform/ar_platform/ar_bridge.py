import json
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import BatteryState
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from . import se3
from .tracking import PathTracker, resample_path, wrap

class ArBridge(Node):
    def __init__(self):
        super().__init__('ar_bridge')
        p = self.declare_parameter
        p('pose_topic', '/localization/pose')
        p('pose_type', 'PoseStamped')
        p('path_topic', '/plan')
        p('state_topic', '')
        p('battery_topic', '')
        p('loc_status_topic', '/localization/status')
        p('robot_name', 'ROBOT 01')
        p('map_frame', 'map')
        p('lookahead', 0.8)
        p('rate', 10.0)
        p('path_step', 0.05)
        g = lambda n: self.get_parameter(n).value
        self.map_frame = g('map_frame')
        self.name = g('robot_name')
        self.lookahead = float(g('lookahead'))
        self.path_step = float(g('path_step'))

        self.pose = None
        self.vel = [0.0, 0.0]
        self.tracker = None
        self.path_xy = None
        self.path_id = 0
        self.state = 'Unknown'
        self.battery = None
        self.loc = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        ptype = g('pose_type')
        cls = {'PoseStamped': PoseStamped, 'PoseWithCovarianceStamped': PoseWithCovarianceStamped, 'Odometry': Odometry}[ptype]
        self.create_subscription(cls, g('pose_topic'), self.on_pose, 20)
        self.create_subscription(Path, g('path_topic'), self.on_path, 5)
        if g('state_topic'):
            self.create_subscription(String, g('state_topic'), lambda m: setattr(self, 'state', m.data), 5)
        if g('battery_topic'):
            self.create_subscription(BatteryState, g('battery_topic'), self.on_battery, 5)
        if g('loc_status_topic'):
            self.create_subscription(String, g('loc_status_topic'), self.on_loc, 5)

        self.pub_state = self.create_publisher(String, '/ar/state', 10)
        self.pub_path = self.create_publisher(Path, '/ar/path', 2)
        self.create_timer(1.0 / float(g('rate')), self.on_timer)
        self.create_timer(1.0, self.publish_path)
        self.get_logger().info('ar_bridge: pose=%s(%s) path=%s' % (g('pose_topic'), ptype, g('path_topic')))

    def on_pose(self, msg):
        pose = msg.pose.pose if hasattr(msg.pose, 'pose') else msg.pose
        q = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
        T = se3.make_T(se3.quat_to_rot(q), [pose.position.x, pose.position.y, pose.position.z])
        t = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if self.pose is not None:
            t0, T0 = self.pose
            dt = t - t0
            if 1e-3 < dt < 1.0:
                dx, dy = T[0, 3] - T0[0, 3], T[1, 3] - T0[1, 3]
                yaw0, yaw1 = se3.yaw_of(T0), se3.yaw_of(T)
                v = (dx * math.cos(yaw1) + dy * math.sin(yaw1)) / dt
                w = wrap(yaw1 - yaw0) / dt
                a = 0.3
                self.vel = [(1 - a) * self.vel[0] + a * v, (1 - a) * self.vel[1] + a * w]
        self.pose = (t, T)

    def on_path(self, msg):
        if len(msg.poses) < 2:
            self.tracker, self.path_xy = None, None
            return
        xyz = np.array([[ps.pose.position.x, ps.pose.position.y, ps.pose.position.z] for ps in msg.poses])
        frame = msg.header.frame_id or self.map_frame
        if frame != self.map_frame:
            try:
                tf = self.tf_buffer.lookup_transform(self.map_frame, frame, Time())
                tr, rq = tf.transform.translation, tf.transform.rotation
                T = se3.make_T(se3.quat_to_rot([rq.x, rq.y, rq.z, rq.w]), [tr.x, tr.y, tr.z])
                xyz = se3.transform_points(T, xyz)
            except Exception as e:
                self.get_logger().warn('cannot transform path from %s: %s' % (frame, e), throttle_duration_sec=2.0)
                return
        xy = resample_path(xyz[:, :2], self.path_step)
        if self.path_xy is not None and len(xy) == len(self.path_xy) and np.allclose(xy, self.path_xy, atol=1e-3):
            return
        self.path_xy = xy
        self.tracker = PathTracker(xy)
        self.path_id += 1
        self.publish_path()

    def on_battery(self, msg):
        pct = msg.percentage
        self.battery = float(pct * 100.0 if pct <= 1.0 else pct)

    def on_loc(self, msg):
        try:
            self.loc = json.loads(msg.data)
        except ValueError:
            pass

    def publish_path(self):
        if self.path_xy is None:
            return
        m = Path()
        m.header.frame_id = self.map_frame
        m.header.stamp = self.get_clock().now().to_msg()
        for x, y in self.path_xy:
            ps = PoseStamped()
            ps.header = m.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.w = 1.0
            m.poses.append(ps)
        self.pub_path.publish(m)

    def on_timer(self):
        if self.pose is None:
            return
        t, T = self.pose
        yaw = se3.yaw_of(T)
        track = None
        if self.tracker is not None:
            track = self.tracker.query(T[0, 3], T[1, 3], yaw, lookahead=self.lookahead)
        out = {'stamp': t, 'name': self.name, 'pose': {'x': T[0, 3], 'y': T[1, 3], 'z': T[2, 3], 'yaw': yaw}, 'vel': {'v': self.vel[0], 'w': self.vel[1]}, 'state': self.state, 'battery': self.battery, 'loc': self.loc, 'track': track, 'path_id': self.path_id}
        self.pub_state.publish(String(data=json.dumps(out)))

def main():
    rclpy.init()
    node = ArBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__':
    main()
