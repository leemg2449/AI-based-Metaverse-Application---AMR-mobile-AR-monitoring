#!/usr/bin/env python3
import argparse
import json
import math

import numpy as np

import extrinsics_io
import se3

def find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find_key(v, key)
            if r is not None:
                return r
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calib', required=True)
    ap.add_argument('--extrinsics', default=extrinsics_io.DEFAULT)
    a = ap.parse_args()
    with open(a.calib) as f:
        js = json.load(f)
    v = find_key(js, 'T_lidar_camera')
    if v is None:
        raise SystemExit('T_lidar_camera not found in %s' % a.calib)
    v = [float(x) for x in v]
    T_lc = se3.make_T(se3.quat_to_rot(v[3:7]), v[0:3])
    T_bl, _, robot = extrinsics_io.current(a.extrinsics)
    T_bc = T_bl @ T_lc
    z_axis = T_bc[:3, 2]
    print('[T_lidar_color] xyz=%s' % np.round(T_lc[:3, 3], 4))
    print('[T_base_color ] camera at x=%.3f y=%.3f z=%.3f m (above floor), optical axis=%s, ' 'pitch-down=%.1f deg' % (T_bc[0, 3], T_bc[1, 3], T_bc[2, 3], np.round(z_axis, 3), math.degrees(math.asin(max(-1, min(1, -z_axis[2]))))))
    extrinsics_io.save(T_bl, T_lc, robot, a.extrinsics)

if __name__ == '__main__':
    main()
