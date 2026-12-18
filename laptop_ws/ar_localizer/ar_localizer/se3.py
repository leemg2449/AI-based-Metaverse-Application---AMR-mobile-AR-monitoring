import math

import numpy as np
import yaml

def quat_to_rot(q):
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def rot_to_quat(R):
    R = np.asarray(R, dtype=float)
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    if q[3] < 0:
        q = -q
    return q / np.linalg.norm(q)

def rpy_to_rot(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def rot_to_rpy(R):
    R = np.asarray(R, dtype=float)
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw

def make_T(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T

def inv_T(T):
    Ti = np.eye(4)
    R = T[:3, :3]
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ T[:3, 3]
    return Ti

def yaw_of(T):
    return math.atan2(T[1, 0], T[0, 0])

def planar_T(x, y, yaw, z=0.0):
    return make_T(rpy_to_rot(0.0, 0.0, yaw), [x, y, z])

def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def transform_points(T, P):
    P = np.asarray(P)
    return P @ T[:3, :3].T + T[:3, 3]

def T_from_entry(entry):
    if entry is None:
        return np.eye(4)
    if 'matrix' in entry and entry['matrix'] is not None:
        T = np.array(entry['matrix'], dtype=float).reshape(4, 4)
        return T
    xyz = entry.get('xyz', [0.0, 0.0, 0.0])
    if 'quat_xyzw' in entry and entry['quat_xyzw'] is not None:
        return make_T(quat_to_rot(entry['quat_xyzw']), xyz)
    rpy = entry.get('rpy_deg', [0.0, 0.0, 0.0])
    r, p, y = [math.radians(float(v)) for v in rpy]
    return make_T(rpy_to_rot(r, p, y), xyz)

def load_extrinsics(path):
    with open(path, 'r') as f:
        data = yaml.safe_load(f)
    out = {}
    for key in ('T_base_lidar', 'T_lidar_color'):
        out[key] = T_from_entry(data.get(key))
    out['robot'] = data.get('robot', {})
    out['raw'] = data
    return out

def T_to_pose_msg_fields(T):
    q = rot_to_quat(T[:3, :3])
    return T[:3, 3].copy(), q
