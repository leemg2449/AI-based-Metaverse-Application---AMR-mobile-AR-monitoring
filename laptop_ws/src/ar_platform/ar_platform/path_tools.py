import csv
import os

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from .tracking import resample_path

def _make_path(node, xy, frame):
    m = Path()
    m.header.frame_id = frame
    m.header.stamp = node.get_clock().now().to_msg()
    for x, y in xy:
        ps = PoseStamped()
        ps.header = m.header
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.w = 1.0
        m.poses.append(ps)
    return m

class PathRecorder(Node):
    def __init__(self):
        super().__init__('path_recorder')
        self.declare_parameter('csv_path', os.path.expanduser('~/amr_ar_ws/data/paths/demo_path.csv'))
        self.declare_parameter('frame', 'map')
        self.csv = self.get_parameter('csv_path').value
        self.frame = self.get_parameter('frame').value
        os.makedirs(os.path.dirname(self.csv), exist_ok=True)
        self.pts = []
        self.pub = self.create_publisher(Path, '/path_recorder/preview', 2)
        self.create_subscription(PointStamped, '/clicked_point', self.on_click, 10)
        self.get_logger().info('RViz "Publish Point" tool -> click waypoints. Saving to %s' % self.csv)

    def on_click(self, msg):
        if msg.header.frame_id and msg.header.frame_id != self.frame:
            self.get_logger().warn('clicked in frame %s, expected %s (set RViz Fixed Frame to map)' % (msg.header.frame_id, self.frame))
            return
        self.pts.append((msg.point.x, msg.point.y))
        with open(self.csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['x', 'y'])
            w.writerows(self.pts)
        self.get_logger().info('waypoint %d: (%.2f, %.2f) saved' % (len(self.pts), msg.point.x, msg.point.y))
        if len(self.pts) >= 2:
            self.pub.publish(_make_path(self, resample_path(np.array(self.pts), 0.05), self.frame))

class PathPublisher(Node):
    def __init__(self):
        super().__init__('path_publisher')
        self.declare_parameter('csv_path', os.path.expanduser('~/amr_ar_ws/data/paths/demo_path.csv'))
        self.declare_parameter('frame', 'map')
        self.declare_parameter('topic', '/plan')
        self.declare_parameter('step', 0.05)
        self.declare_parameter('rate', 1.0)
        csv_path = self.get_parameter('csv_path').value
        rows = []
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                rows.append((float(r['x']), float(r['y'])))
        self.xy = resample_path(np.array(rows), float(self.get_parameter('step').value))
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(Path, self.get_parameter('topic').value, qos)
        self.frame = self.get_parameter('frame').value
        self.create_timer(1.0 / float(self.get_parameter('rate').value), self.tick)
        self.get_logger().info('publishing %d waypoints (%.1f m) from %s' % (len(self.xy), float(np.sum(np.linalg.norm(np.diff(self.xy, axis=0), axis=1))), csv_path))

    def tick(self):
        self.pub.publish(_make_path(self, self.xy, self.frame))

def _run(cls):
    rclpy.init()
    node = cls()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

def main_recorder():
    _run(PathRecorder)

def main_publisher():
    _run(PathPublisher)
