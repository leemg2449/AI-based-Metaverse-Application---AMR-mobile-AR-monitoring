import math
import os
import shutil

import numpy as np
import yaml

import se3

DEFAULT = os.path.expanduser('~/amr_ar_ws/src/ar_platform/config/extrinsics.yaml')

def load(path=DEFAULT):
    with open(path) as f:
        return yaml.safe_load(f)

def _fmt_matrix(T):
    rows = ['    - [%s]' % ', '.join('%.9f' % v for v in r) for r in np.asarray(T)]
    return '\n'.join(rows)

def _entry_text(T, comment):
    r, p, y = se3.rot_to_rpy(T[:3, :3])
    q = se3.rot_to_quat(T[:3, :3])
    return (comment + '  xyz: [%.6f, %.6f, %.6f]\n' % tuple(T[:3, 3]) + '  rpy_deg: [%.4f, %.4f, %.4f]        # informative\n' % (math.degrees(r), math.degrees(p), math.degrees(y)) + '  quat_xyzw: [%.9f, %.9f, %.9f, %.9f]\n' % tuple(q) + '  matrix:\n' + _fmt_matrix(T) + '\n')

def save(data_T_base_lidar, data_T_lidar_color, robot, path=DEFAULT):
    if os.path.exists(path):
        shutil.copy(path, path + '.bak')
    txt = '# T_a_b: pose of b in a (p_a = T_a_b * p_b)\n\n'
    txt += _entry_text(data_T_base_lidar, '# base_link (footprint centre on floor) -> os_sensor\nT_base_lidar:\n')
    txt += '\n'
    txt += _entry_text(data_T_lidar_color, '# os_sensor -> D435i colour optical frame (mapping mast)\nT_lidar_color:\n')
    txt += '\nrobot:\n' + ''.join('  %s: %s\n' % (k, ('"%s"' % v) if isinstance(v, str) else v) for k, v in robot.items())
    with open(path, 'w') as f:
        f.write(txt)
    print('[write] %s  (backup: %s.bak)' % (path, path))

def current(path=DEFAULT):
    d = load(path)
    return se3.T_from_entry(d.get('T_base_lidar')), se3.T_from_entry(d.get('T_lidar_color')), d.get('robot', {})
