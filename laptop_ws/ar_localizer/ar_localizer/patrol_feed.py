import math

import numpy as np

class PatrolFeed:
    def __init__(self, transform):
        T = np.asarray(transform, dtype=float)
        if(T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[2:], [[0, 0, 1, 0], [0, 0, 0, 1]]) or not np.allclose(T[:2, 2], 0) or not np.allclose(T[:2, :2].T @ T[:2, :2], np.eye(2)) or not np.isclose(np.linalg.det(T[:2, :2]), 1)):
            raise ValueError('Patrol map transform must be a planar rigid transform')
        self.rotation = T[:2, :2]
        self.translation = T[:2, 3]
        self.yaw = math.atan2(T[1, 0], T[0, 0])

    def convert(self, msg):
        if msg.header.frame_id.lstrip('/') != 'map':
            raise ValueError(f'Expected PatrolStatus in map, got {msg.header.frame_id!r}')
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        pose = None
        if msg.pose_valid and all(map(math.isfinite, (msg.x_m, msg.y_m, msg.heading_rad))):
            x, y = self.rotation @ [msg.x_m, msg.y_m] + self.translation
            yaw = (msg.heading_rad + self.yaw + math.pi) % (2 * math.pi) - math.pi
            pose = dict(x=float(x), y=float(y), yaw=yaw)
        speed = msg.speed_mps if msg.speed_valid and math.isfinite(msg.speed_mps) else None
        command = msg.commanded_speed_mps if math.isfinite(msg.commanded_speed_mps) else None
        battery = msg.battery_percent if math.isfinite(msg.battery_percent) else None
        state = dict(stamp=stamp, name='PATROL', state=msg.phase or '?', reason=msg.reason, live=msg.live, active=msg.active, pose=pose, vel=dict(v=speed), commanded_speed=command, battery=battery, battery_simulated=msg.battery_simulated, track=None, patrol=True)

        route = None
        endpoints = np.array([[msg.from_x_m, msg.from_y_m], [msg.to_x_m, msg.to_y_m]])
        if msg.leg_active and np.isfinite(endpoints).all():
            origin, goal = endpoints @ self.rotation.T + self.translation
            state['leg'] = (msg.from_waypoint, msg.to_waypoint)
            delta = goal - origin
            length = np.linalg.norm(delta)
            if length > 1e-6:
                route = np.linspace(origin, goal, max(2, math.ceil(length / 0.05) + 1))
                metrics = (msg.lateral_error_m, msg.heading_error_rad, msg.target_distance_m)
                if msg.tracking_valid and pose is not None and all(map(math.isfinite, metrics)):
                    fraction = float(np.clip((np.array([pose['x'], pose['y']]) - origin) @ delta / length**2, 0, 1))
                    state['track'] = dict(idx=min(len(route) - 2, int(fraction * (len(route) - 1))), proj=origin + fraction * delta, target=goal, lat_err=metrics[0], head_err=metrics[1], remaining=metrics[2], progress=fraction)
        return state, route
