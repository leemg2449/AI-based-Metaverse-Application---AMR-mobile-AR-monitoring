import json
import math
import random
import time

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from geometry_msgs.msg import PoseWithCovarianceStamped
from kitech_msgs.msg import ControlCmd
from kitech_patrol_interfaces.msg import PatrolStatus
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Bool, Float32, String
from std_srvs.srv import SetBool

from . import route
from .markers import START_RADIUS, marker_publisher, show

LATERAL_LIMIT = 0.20
HEADING_LIMIT = math.radians(18)
TRACKING_LOOKAHEAD = 0.75
TRACKING_YAW_LIMIT = 0.22
INPUT_TIMEOUT = 0.5
RF_MANUAL_DWELL = 0.15
FITNESS_GRACE_PERIOD = 0.25
ALIGNMENT_HOLD_TIMEOUT = 0.8
ALIGNMENT_RECOVERY_DWELL = 0.2

def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))

class Patrol(Node):
    def __init__(self):
        super().__init__('kitech_patrol')
        map_path = self.declare_parameter('map_path', '').value
        route_path = self.declare_parameter('route_path', '').value
        if not map_path or not route_path:
            raise ValueError('map_path와 route_path를 지정하세요.')
        self.data = route.load(route_path, map_path)
        self.live = self.declare_parameter('live', False).value
        self.speed = self.declare_parameter('linear_speed', 0.15).value
        self.yaw_rate = self.declare_parameter('max_yaw_rate', 0.35).value
        if not (0.0 < self.speed <= 0.30 and 0.0 < self.yaw_rate <= 0.60):
            raise ValueError('linear_speed는 (0, 0.30], max_yaw_rate는 (0, 0.60] 범위여야 합니다.')
        self.command_topic = '/kitech/control/cmd' if self.live else '/kitech/patrol/preview_cmd'
        self.command = self.create_publisher(ControlCmd, self.command_topic, 1)
        self.markers = marker_publisher(self)
        show(self.markers, self.data['points'], self.data['next'], self.data['start'])
        self.pose = None
        self.pose_time = self.alignment_time = -math.inf
        self.alignment_ok = False
        self.last_alignment_ok_time = -math.inf
        self.alignment_detail = ''
        self.phase = 'idle'
        self.reason = 'Waiting for RF auto mode' if self.live else 'Waiting for enable'
        self.source = self.target = self.origin = None
        self.approach = False
        self.rf_auto = self.rf_alive = False
        self.rf_time = self.rf_alive_time = -math.inf
        self.rf_manual_since = None
        self.rf_start_armed = True
        self.speed_actual = math.nan
        self.speed_time = -math.inf
        self.battery_percent = math.nan
        self.next_battery_update = -math.inf
        self.telemetry = self.create_publisher(String, '/kitech/patrol/status', 1)
        self.ar_status = self.create_publisher(PatrolStatus, '/kitech/patrol/ar_status', qos_profile_sensor_data)
        self.rf_sub = self.create_subscription(Bool, '/kitech/husky/rf_auto_mode', self.on_rf, 1)
        self.rf_alive_sub = self.create_subscription(Bool, '/kitech/husky/rf_alive', self.on_rf_alive, 1)
        self.speed_sub = self.create_subscription(Float32, '/kitech/vehicle/speed_actual', self.on_speed, qos_profile_sensor_data)
        self.last_linear = 0.0
        self.pose_sub = self.create_subscription(PoseWithCovarianceStamped, '/pcl_pose', self.on_pose, 1)
        self.alignment_sub = self.create_subscription(DiagnosticArray, '/alignment_status', self.on_alignment, 1)
        self.enable_srv = self.create_service(SetBool, '~/enable', self.enable)
        self.timer = self.create_timer(0.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.status_timer = self.create_timer(0.2, self.publish_status, clock=Clock(clock_type=ClockType.STEADY_TIME))
        trigger = 'RF auto mode' if self.live else '~/enable (preview)'
        self.get_logger().info(f'Command output {self.command_topic}. Start trigger: {trigger}')

    def on_pose(self, message):
        pose = message.pose.pose
        q = pose.orientation
        norm = math.hypot(q.x, q.y, q.z, q.w)
        if(message.header.frame_id != 'map' or norm < 1e-6 or not all(math.isfinite(v) for v in (pose.position.x, pose.position.y, pose.position.z, norm))):
            self.pose = None
            return
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), norm * norm - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (pose.position.x, pose.position.y, yaw)
        self.pose_z = pose.position.z
        self.pose_time = time.monotonic()

    def on_alignment(self, message):
        for status in message.status:
            if status.name == 'lidar_localization_ros2/alignment':
                self.alignment_ok = status.level == DiagnosticStatus.OK
                self.alignment_detail = status.message
                self.alignment_time = time.monotonic()
                if self.alignment_ok:
                    self.last_alignment_ok_time = self.alignment_time
                else:
                    values = {item.key: item.value for item in status.values}
                    if(status.level != DiagnosticStatus.WARN or status.message != 'fitness_score_over_threshold_rejected' or values.get('has_converged') != 'true' or values.get('reinitialization_requested') != 'false' or values.get('reinitialization_request_latched') != 'false'):
                        self.last_alignment_ok_time = -math.inf
                return

    def on_rf(self, message):
        self.rf_auto = message.data
        self.rf_time = time.monotonic()

    def on_rf_alive(self, message):
        self.rf_alive = message.data
        self.rf_alive_time = time.monotonic()

    def on_speed(self, message):
        self.speed_actual = message.data
        self.speed_time = time.monotonic()

    def rf_available(self, now):
        return (self.rf_alive and now - self.rf_alive_time <= INPUT_TIMEOUT and now - self.rf_time <= INPUT_TIMEOUT)

    def blocked(self, now, *, require_alignment=True):
        if self.live:
            if self.count_publishers(self.command_topic) != 1:
                return 'Another control command publisher is active'
            if not self.rf_available(now) or not self.rf_auto:
                return 'RF auto mode missing, inactive or stale'
        if self.pose is None or now - self.pose_time > INPUT_TIMEOUT:
            return 'Localization pose missing or stale'
        if now - self.alignment_time > INPUT_TIMEOUT:
            return 'Scan matching status missing or stale'
        if require_alignment and not self.alignment_ok:
            return f'Scan matching not OK: {self.alignment_detail}'
        return None

    def update_rf_start(self, now):
        if not self.rf_available(now) or self.rf_auto:
            self.rf_manual_since = None
            return
        if self.rf_manual_since is None:
            self.rf_manual_since = now
        elif now - self.rf_manual_since >= RF_MANUAL_DWELL:
            self.rf_start_armed = True

    def start(self, now):
        start = self.data['start']
        approach = math.dist(self.pose[:2], self.data['points'][start][:2]) > START_RADIUS
        self.rf_start_armed = False
        self.begin_leg(start, now, approach=approach)
        return f'Connecting current position to {start}' if approach else 'Patrol started'

    def enable(self, request, response):
        if not request.data:
            self.stop('Stopped by operator')
            response.success, response.message = True, self.reason
            return response
        if self.phase != 'idle':
            response.success, response.message = True, 'Patrol already active'
            return response
        now = time.monotonic()
        reason = self.blocked(now)
        if reason is not None:
            self.reason = reason
            response.success, response.message = False, reason
            return response
        response.success, response.message = True, self.start(now)
        return response

    def begin_leg(self, source, now, *, approach=False):
        self.approach = approach
        self.source = 'Current position' if approach else source
        self.target = source if approach else self.data['next'][source]
        self.origin = self.pose[:2] if approach else self.data['points'][source][:2]
        self.phase, self.ready_at = 'settle', now + 0.35
        self.reason = ''
        self.get_logger().info(f'{self.source} -> {self.target}')

    def leg_metrics(self):
        x, y, yaw = self.pose
        sx, sy = self.origin
        gx, gy, _ = self.data['points'][self.target]
        dx, dy = gx - x, gy - y
        length = math.hypot(gx - sx, gy - sy)
        ux, uy = (gx - sx) / length, (gy - sy) / length
        lateral = uy * (sx - x) + ux * (y - sy)
        remaining = dx * ux + dy * uy
        lookahead = min(TRACKING_LOOKAHEAD, max(0.20, remaining))
        desired_heading = math.atan2(dy, dx)
        if remaining > 0.25:
            desired_heading = math.atan2(uy, ux) - math.atan2(lateral, lookahead)
        return math.hypot(dx, dy), lateral, remaining, wrap(desired_heading - yaw)

    def publish_status(self):
        now = time.monotonic()
        status = {'live': self.live, 'phase': self.phase, 'reason': self.reason, 'gate': self.blocked(now), 'source': self.source, 'target': self.target, 'lateral_limit': LATERAL_LIMIT, 'heading_limit': math.degrees(HEADING_LIMIT), 'start': self.data['start']}
        start_xy = self.data['points'][self.data['start']][:2]
        if self.pose is not None and now - self.pose_time <= INPUT_TIMEOUT:
            status['pose'] = [*self.pose, self.pose_z]
            status['start_distance'] = math.dist(self.pose[:2], start_xy)
            if self.phase == 'idle' and status['start_distance'] > START_RADIUS:
                status['approach'] = [self.pose[:2], start_xy]
                status['approach_preview'] = True
            if self.target is not None:
                distance, lateral, _, heading = self.leg_metrics()
                status.update(distance=distance, lateral=lateral, heading=math.degrees(heading))
        if self.approach and self.phase != 'idle':
            status['approach'] = [self.origin, self.data['points'][self.target][:2]]
        self.telemetry.publish(String(data=json.dumps(status)))
        self.publish_ar_status(status, now)

    def publish_ar_status(self, status, now):
        if now >= self.next_battery_update:
            self.battery_percent = round(random.uniform(85.0, 90.0), 1)
            self.next_battery_update = now + 5.0
        msg = PatrolStatus()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.live = self.live
        msg.active = self.phase != 'idle'
        msg.rf_auto = self.rf_available(now) and self.rf_auto
        msg.phase = self.phase
        msg.reason = status['reason'] or status['gate'] or ''
        msg.pose_valid = 'pose' in status
        msg.x_m, msg.y_m, msg.heading_rad = status.get('pose', (math.nan,) * 4)[:3]
        msg.battery_simulated = True
        msg.battery_percent = self.battery_percent
        msg.leg_active = msg.active and self.target is not None
        msg.approach = msg.leg_active and self.approach
        if msg.leg_active:
            msg.from_waypoint, msg.to_waypoint = self.source, self.target
            msg.from_x_m, msg.from_y_m = self.origin
            msg.to_x_m, msg.to_y_m = self.data['points'][self.target][:2]
        else:
            msg.from_x_m = msg.from_y_m = msg.to_x_m = msg.to_y_m = math.nan
        msg.tracking_valid = (msg.leg_active and 'lateral' in status and self.alignment_ok and now - self.alignment_time <= INPUT_TIMEOUT)
        msg.lateral_error_m = status['lateral'] if msg.tracking_valid else math.nan
        msg.heading_error_rad = math.radians(status['heading']) if msg.tracking_valid else math.nan
        msg.target_distance_m = status['distance'] if msg.tracking_valid else math.nan
        msg.speed_valid = now - self.speed_time <= INPUT_TIMEOUT and math.isfinite(self.speed_actual)
        msg.speed_mps = self.speed_actual if msg.speed_valid else math.nan
        msg.commanded_speed_mps = self.last_linear
        self.ar_status.publish(msg)

    def send(self, linear=0.0, angular=0.0, enabled=False):
        msg = ControlCmd()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.use_yaw_rate = True
        msg.ai_enable = int(enabled)
        msg.linear_speed = linear
        msg.yaw_rate = angular
        self.command.publish(msg)
        self.last_linear = linear

    def stop(self, reason=None):
        self.phase = 'idle'
        self.rf_start_armed = False
        self.rf_manual_since = None
        self.send()
        self.reason = reason or 'Patrol stopped'
        if reason:
            self.get_logger().warning(f'Patrol stopped. {reason}')

    def update_alignment_hold(self, now):
        if self.phase != 'alignment_hold':
            if self.alignment_ok:
                return False
            if(self.phase == 'drive' and self.last_linear > 0.0 and now - self.last_alignment_ok_time < FITNESS_GRACE_PERIOD):
                return False
            self.send()
            self.phase = 'alignment_hold'
            self.hold_until = now + ALIGNMENT_HOLD_TIMEOUT
            self.alignment_recovered_at = None
            self.reason = f'Waiting for scan matching: {self.alignment_detail}'
            self.get_logger().warning(self.reason)
            return True
        if now >= self.hold_until:
            self.stop(f'Scan matching did not stabilize: {self.alignment_detail}')
            return True
        if not self.alignment_ok:
            self.alignment_recovered_at = None
            self.reason = f'Waiting for scan matching: {self.alignment_detail}'
        elif self.alignment_recovered_at is None:
            self.alignment_recovered_at = now
        elif now - self.alignment_recovered_at >= ALIGNMENT_RECOVERY_DWELL:
            self.phase = 'rotate'
            self.reason = 'Scan matching recovered; realigning'
            self.get_logger().info(self.reason)
            return False
        self.send()
        return True

    def tick(self):
        now = time.monotonic()
        if self.live:
            self.update_rf_start(now)
        if self.phase == 'idle':
            if self.live and self.rf_start_armed and self.blocked(now) is None:
                self.start(now)
            return
        reason = self.blocked(now, require_alignment=False)
        if reason:
            self.stop(reason)
            return
        if self.update_alignment_hold(now):
            return
        distance, lateral, remaining, error = self.leg_metrics()
        if distance <= 0.12:
            self.send()
            self.begin_leg(self.target, now)
            return
        if self.phase == 'settle':
            self.send()
            if now >= self.ready_at:
                self.phase = 'rotate'
            return
        if abs(lateral) > LATERAL_LIMIT:
            self.stop(f'Cross-track {lateral:+.2f} m exceeds {LATERAL_LIMIT:.2f} m')
            return
        if remaining <= 0.0:
            self.stop('Passed the target outside the arrival radius')
            return
        if self.phase == 'rotate':
            if abs(error) <= math.radians(3):
                self.send()
                self.phase, self.ready_at = 'drive', now + 0.25
            else:
                rate = min(self.yaw_rate, max(0.10, abs(error)))
                self.send(angular=math.copysign(rate, error), enabled=True)
            return
        if now < self.ready_at:
            self.send()
        elif abs(error) > HEADING_LIMIT:
            self.send()
            self.phase, self.ready_at = 'settle', now + 0.35
            self.reason = f'Realigning: heading error {math.degrees(error):+.1f} deg'
        else:
            self.reason = ''
            speed = min(self.speed * math.cos(error), max(0.04, 0.6 * distance), self.last_linear + 0.01)
            steering = min(self.yaw_rate, TRACKING_YAW_LIMIT)
            angular = max(-steering, min(steering, 1.3 * error))
            self.send(linear=speed, angular=angular, enabled=True)

def main():
    rclpy.init()
    node = None
    try:
        node = Patrol()
        rclpy.spin(node)
    except(KeyboardInterrupt, ExternalShutdownException):
        pass
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(str(error)) from error
    finally:
        if node is not None:
            if rclpy.ok():
                node.stop()
            node.destroy_node()
        rclpy.try_shutdown()
