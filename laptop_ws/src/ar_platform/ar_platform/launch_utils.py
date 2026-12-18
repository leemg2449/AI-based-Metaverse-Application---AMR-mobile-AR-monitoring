import math
import os

import yaml

def _rot_to_rpy(R):
    pitch = math.asin(max(-1.0, min(1.0, -R[2][0])))
    roll = math.atan2(R[2][1], R[2][2])
    yaw = math.atan2(R[1][0], R[0][0])
    return roll, pitch, yaw

def _quat_to_rot(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]

def entry_to_xyz_rpy(entry):
    if entry.get('matrix'):
        M = entry['matrix']
        R = [row[:3] for row in M[:3]]
        return M[0][3], M[1][3], M[2][3], *_rot_to_rpy(R)
    x, y, z = entry.get('xyz', [0, 0, 0])
    if entry.get('quat_xyzw'):
        return x, y, z, *_rot_to_rpy(_quat_to_rot(entry['quat_xyzw']))
    r, p, yw = [math.radians(v) for v in entry.get('rpy_deg', [0, 0, 0])]
    return x, y, z, r, p, yw

def static_tf_args(extrinsics_path, key, parent, child):
    with open(os.path.expanduser(extrinsics_path)) as f:
        data = yaml.safe_load(f)
    x, y, z, r, p, yw = entry_to_xyz_rpy(data[key])
    return ['--x', '%.6f' % x, '--y', '%.6f' % y, '--z', '%.6f' % z, '--roll', '%.6f' % r, '--pitch', '%.6f' % p, '--yaw', '%.6f' % yw, '--frame-id', parent, '--child-frame-id', child]
