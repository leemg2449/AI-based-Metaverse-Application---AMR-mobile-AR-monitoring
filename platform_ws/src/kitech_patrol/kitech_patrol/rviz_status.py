import json
import math
import time

from geometry_msgs.msg import Point
from interactive_markers.interactive_marker_server import InteractiveMarkerServer
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import SetBool
from visualization_msgs.msg import InteractiveMarker, InteractiveMarkerControl
from visualization_msgs.msg import InteractiveMarkerFeedback, Marker, MarkerArray

from . import route

BUTTON_NAMESPACE = '/kitech/patrol/buttons'
TEXT_TOPIC = '/kitech/patrol/overlay_text'
VISUAL_TOPIC = '/kitech/patrol/live_markers'

def marker(kind, name, color, scale):
    item = Marker(type=kind, ns=name)
    item.header.frame_id = 'map'
    item.pose.orientation.w = 1.0
    item.color.r, item.color.g, item.color.b, item.color.a = color
    item.scale.x, item.scale.y, item.scale.z = scale
    return item

def controls(position):
    x, y, z = position
    for index, (name, color) in enumerate((('START', (0.08, 0.48, 0.25, 1.0)), ('STOP', (0.70, 0.15, 0.16, 1.0)))):
        button = InteractiveMarker(name=name, description=name, scale=1.0)
        button.header.frame_id = 'map'
        button.pose.position = Point(x=x + index * 1.15 - 0.6, y=y + 1.25, z=z + 1.8)
        button.pose.orientation.w = 1.0
        control = InteractiveMarkerControl(name=name, always_visible=True, interaction_mode=InteractiveMarkerControl.BUTTON)
        control.orientation.w = 1.0
        plate = marker(Marker.CUBE, '', color, (1.0, 0.56, 0.08))
        label = marker(Marker.TEXT_VIEW_FACING, '', (1.0, 1.0, 1.0, 1.0), (0., 0., 0.26))
        label.pose.position.z = 0.12
        plate.header.frame_id = label.header.frame_id = ''
        label.text = name
        control.markers = [plate, label]
        button.controls = [control]
        yield button

def live_markers(status):
    markers = [Marker(action=Marker.DELETEALL)]
    if 'approach' in status:
        line = marker(Marker.LINE_STRIP, 'approach', (1., 0.18, 0.76, 1.), (0.07, 0., 0.))
        if status.get('approach_preview'):
            line.color.a = 0.50
        line.points = [Point(x=x, y=y, z=0.55) for x, y in status['approach']]
        markers.append(line)
    if 'pose' in status:
        x, y, heading, z = status['pose']
        z += 2.0
        halo = marker(Marker.LINE_STRIP, 'vehicle_outline', (0., 0., 0., 1.), (0.10, 0., 0.))
        ring = marker(Marker.LINE_STRIP, 'vehicle_center', (0., 0.92, 1., 1.), (0.045, 0., 0.))
        ring.points = halo.points = [Point(x=x + 0.18 * math.cos(i * math.tau / 32), y=y + 0.18 * math.sin(i * math.tau / 32), z=z) for i in range(33)]
        arrow = marker(Marker.ARROW, 'vehicle_forward', (0., 0.92, 1., 1.), (0.10, 0.24, 0.26))
        arrow.points = [Point(x=x, y=y, z=z + 0.02), Point(x=x + 0.75 * math.cos(heading), y=y + 0.75 * math.sin(heading), z=z + 0.02)]
        markers.extend([halo, ring, arrow])
    return MarkerArray(markers=markers)

class PatrolRviz(Node):
    def __init__(self):
        super().__init__('kitech_patrol_rviz')
        data = route.load(self.declare_parameter('route_path', '').value, self.declare_parameter('map_path', '').value)
        self.client = self.create_client(SetBool, '/kitech_patrol/enable')
        self.status = {}
        self.status_time = self.can_time = -math.inf
        self.can_text = ''
        self.action_text = ''
        self.visual = self.create_publisher(MarkerArray, VISUAL_TOPIC, 1)
        self.text = self.create_publisher(String, TEXT_TOPIC, 1)
        self.status_sub = self.create_subscription(String, '/kitech/patrol/status', self.on_status, 1)
        self.can_sub = self.create_subscription(String, '/kitech/husky/status', self.on_can, 1)
        self.server = InteractiveMarkerServer(self, BUTTON_NAMESPACE)
        for button in controls(data['points'][data['start']]):
            self.server.insert(button, feedback_callback=self.on_button, feedback_type=InteractiveMarkerFeedback.BUTTON_CLICK)
        self.server.applyChanges()
        self.timer = self.create_timer(0.25, self.draw)

    def on_status(self, message):
        try:
            self.status = json.loads(message.data)
        except ValueError:
            return
        self.status_time = time.monotonic()

    def on_can(self, message):
        self.can_text, self.can_time = message.data, time.monotonic()

    def on_button(self, feedback):
        if feedback.marker_name not in ('START', 'STOP'):
            return
        if not self.client.service_is_ready():
            self.action_text = 'Patrol enable service unavailable'
            return
        future = self.client.call_async(SetBool.Request(data=feedback.marker_name == 'START'))
        future.add_done_callback(self.on_response)

    def on_response(self, future):
        try:
            result = future.result()
            self.action_text = ('OK: ' if result.success else 'Rejected: ') + result.message
        except Exception as error:
            self.action_text = f'Service error: {error}'

    def draw(self):
        now = time.monotonic()
        status = self.status if now - self.status_time <= 1.0 else {}
        self.visual.publish(live_markers(status))
        mode = ('LIVE' if status['live'] else 'PREVIEW') if status else 'OFFLINE'
        phase = status.get('phase', 'waiting').upper()
        rows = [f'Patrol  {mode}  /  {phase}']
        if status.get('target'):
            rows.append(f"Leg: {status['source']} -> {status['target']}")
        if 'lateral' in status:
            rows.append(f"Cross-track: {status['lateral']:+.2f} m" f"  (limit {status['lateral_limit']:.2f} m)")
            rows.append(f"Heading error: {status['heading']:+.1f} deg" f"   Target: {status['distance']:.2f} m")
        if 'start_distance' in status:
            rows.append(f"Distance to START {status['start']}: {status['start_distance']:.2f} m")
        if status.get('reason'):
            rows.append(status['reason'])
        if status.get('gate') and status['gate'] != status.get('reason'):
            rows.append(status['gate'])
        if mode == 'LIVE':
            can = self.can_text if now - self.can_time <= 1.0 else 'no status'
            rows.append(f'CAN: {can}')
        if self.action_text:
            rows.append(self.action_text)
        self.text.publish(String(data='\n'.join(rows)))

def main():
    rclpy.init()
    node = None
    try:
        node = PatrolRviz()
        rclpy.spin(node)
    except(KeyboardInterrupt, ExternalShutdownException):
        pass
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(str(error)) from error
    finally:
        if node is not None:
            node.server.shutdown()
            node.destroy_node()
        rclpy.try_shutdown()
