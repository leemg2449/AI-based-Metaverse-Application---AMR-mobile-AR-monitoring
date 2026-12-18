import math

from geometry_msgs.msg import Point
from rclpy.qos import DurabilityPolicy, QoSProfile
from visualization_msgs.msg import Marker, MarkerArray

START_RADIUS = 0.15

def marker_publisher(node):
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    return node.create_publisher(MarkerArray, '/kitech/patrol/route_markers', qos)

def show(publisher, points, links, start):
    markers = [Marker(action=Marker.DELETEALL)]
    for name, xyz in points.items():
        text = Marker()
        text.header.frame_id = 'map'
        text.ns = 'waypoint'
        text.id = len(markers)
        text.type = Marker.TEXT_VIEW_FACING
        text.pose.position = Point(x=xyz[0] + 0.16, y=xyz[1] + 0.27, z=xyz[2] + 0.60)
        text.pose.orientation.w = 1.0
        text.scale.z = 0.38
        text.color.r = text.color.g = text.color.b = text.color.a = 1.0
        text.text = f'{name} START' if name == start else name
        markers.append(text)
        point = Marker()
        point.header.frame_id = 'map'
        point.ns = 'waypoint_position'
        point.id = len(markers)
        point.type = Marker.SPHERE
        point.pose.position = Point(x=xyz[0], y=xyz[1], z=xyz[2] + 0.30)
        point.pose.orientation.w = 1.0
        point.scale.x = point.scale.y = point.scale.z = 0.14
        point.color.r, point.color.g, point.color.b, point.color.a = ((0.10, 1.0, 0.30, 1.0) if name == start else (1.0, 0.78, 0.12, 1.0))
        markers.append(point)
        if name == start:
            ring = Marker()
            ring.header.frame_id = 'map'
            ring.ns = 'start_radius'
            ring.id = len(markers)
            ring.type = Marker.LINE_STRIP
            ring.pose.orientation.w = 1.0
            ring.scale.x = 0.035
            ring.color.r, ring.color.g, ring.color.b, ring.color.a = 0.10, 1.0, 0.30, 1.0
            for step in range(49):
                angle = math.tau * step / 48
                ring.points.append(Point(x=xyz[0] + START_RADIUS * math.cos(angle), y=xyz[1] + START_RADIUS * math.sin(angle), z=xyz[2] + 0.30))
            markers.append(ring)
        if name in links:
            target = points[links[name]]
            arrow = Marker()
            arrow.header.frame_id = 'map'
            arrow.ns = 'link'
            arrow.id = len(markers)
            arrow.type = Marker.ARROW
            arrow.pose.orientation.w = 1.0
            dx, dy = target[0] - xyz[0], target[1] - xyz[1]
            length = (dx * dx + dy * dy) ** 0.5
            if length < 0.01:
                continue
            ox, oy = -0.06 * dy / length, 0.06 * dx / length
            arrow.points = [Point(x=p[0] + ox, y=p[1] + oy, z=p[2] + 0.30) for p in (xyz, target)]
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.04, 0.12, 0.18
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 1.0, 0.6, 0.1, 1.0
            markers.append(arrow)
    publisher.publish(MarkerArray(markers=markers))
