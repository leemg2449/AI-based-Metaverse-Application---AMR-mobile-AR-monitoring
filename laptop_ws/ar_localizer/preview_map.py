#!/usr/bin/env python3
import argparse

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

def map_clouds(map_file, reference_file=None):
    points = np.asarray(np.load(map_file), dtype=np.float32).reshape(-1, 3)
    if reference_file is None:
        return {'map_cloud': points}
    reference = np.asarray(np.load(reference_file), dtype=np.float32).reshape(-1, 3)
    if len(reference) >= len(points) or not np.array_equal(reference, points[:len(reference)]):
        raise ValueError('The saved map does not contain this reference cloud as its prefix.')
    return {'reference_cloud': reference, 'added_cloud': points[len(reference):]}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('map_file')
    parser.add_argument('--namespace', default='/ar/preview')
    parser.add_argument('--reference')
    args = parser.parse_args()
    clouds = map_clouds(args.map_file, args.reference)
    rclpy.init()
    node = rclpy.create_node('ar_preview_map')
    try:
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        publishers = []
        header = Header(stamp=node.get_clock().now().to_msg(), frame_id='map')
        for suffix, points in clouds.items():
            topic = f'{args.namespace}/{suffix}'
            pub = node.create_publisher(PointCloud2, topic, qos)
            publishers.append(pub)
            pub.publish(point_cloud2.create_cloud_xyz32(header, points))
            node.get_logger().info(f'RViz map: {len(points):,} points on {topic} from {args.map_file}')
        rclpy.spin(node)
    except(KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__':
    main()
