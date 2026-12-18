import math
import time
from itertools import combinations

import numpy as np

from . import se3

def _diff(Ta, Tb):
    d = se3.inv_T(Ta) @ Tb
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(d[:3, :3]) - 1) / 2))))
    return float(np.linalg.norm(d[:3, 3])), ang

def _blend(Ta, Tb, a):
    qa, qb = se3.rot_to_quat(Ta[:3, :3]), se3.rot_to_quat(Tb[:3, :3])
    if np.dot(qa, qb) < 0:
        qb = -qb
    q = (1 - a) * qa + a * qb
    q /= np.linalg.norm(q)
    t = (1 - a) * Ta[:3, 3] + a * Tb[:3, 3]
    return se3.make_T(se3.quat_to_rot(q), t)

def camera_height_ok(T_map_cam, bounds):
    return bounds is None or bounds[0] <= T_map_cam[2, 3] <= bounds[1]

class Aligner:
    def __init__(self, cfg, *, clock=time.monotonic):
        self.cfg = cfg
        self.clock = clock
        self.T = None
        self.pending = []
        self.recovery_hint = None
        self.recovering = False
        self.last_update = None
        self.n_updates = 0
        self.last_event = 'waiting'

    def reset(self):
        self.T, self.pending = None, []
        self.recovering = False
        self.last_update = None
        self.last_event = 'reset'
        self.recovery_hint = None

    def vio_lost(self):
        self.reset()
        self.last_event = 'VIO lost: waiting for map fix'

    def set_manual(self, T_map_cam, T_odom_cam):
        self.T = T_map_cam @ se3.inv_T(T_odom_cam)
        self.pending, self.recovering = [], False
        self.recovery_hint = None
        self.last_update = self.clock()
        self.last_event = 'manual start pose'

    def start_recovery(self, reason, invalidate=False):
        self.pending = []
        self.recovering = True
        self.recovery_hint = None
        if invalidate:
            self.T, self.last_update = None, None
        self.last_event = f'recovery: {reason}'

    def _commit(self, candidate, event, now):
        self.T, self.pending, self.recovering = candidate, [], False
        self.recovery_hint = None
        self.last_update, self.n_updates = now, self.n_updates + 1
        self.last_event = event
        return True

    def _consistent(self, transforms, odom_camera):
        poses = [transform @ odom_camera for transform in transforms]
        differences = (_diff(a, b) for a, b in combinations(poses, 2))
        return all(distance < self.cfg['consistent_m'] and angle < self.cfg['consistent_deg'] for distance, angle in differences)

    def update(self, T_map_cam, T_odom_cam, inliers, global_fix=False, recovery_quality=False):
        c = self.cfg
        if not camera_height_ok(T_map_cam, c.get('camera_height_m')):
            return False
        cand = T_map_cam @ se3.inv_T(T_odom_cam)
        now = self.clock()
        if self.recovering:
            if not global_fix:
                return False
            recent = [fix for fix in self.pending if now - fix[2] <= 6.0]
            previous = recent[-5:]
            self.pending = [*previous, (cand, recovery_quality, now)]
            for other, quality, _ in reversed(previous):
                if quality and recovery_quality and self._consistent([other, cand], T_odom_cam):
                    return self._commit(cand, 'recovery accepted (2 global fixes)', now)
            for a, b in combinations(previous, 2):
                if self._consistent([a[0], b[0], cand], T_odom_cam):
                    return self._commit(cand, 'recovery accepted (3 global fixes)', now)
            self.last_event = f'recovery: checking {len(self.pending)} recent global fixes'
            return False
        if self.T is None:
            strong = inliers >= c['strong_inliers']
            if not strong:
                self.pending.append(cand)
                self.pending = self.pending[-3:]
                if len(self.pending) >= 2:
                    if self._consistent(self.pending[-2:], T_odom_cam):
                        strong = True
            if strong:
                return self._commit(cand, 'initialized', now)
            else:
                self.last_event = 'init: waiting for a consistent 2nd fix'
            return strong
        dt, da = _diff(self.T @ T_odom_cam, T_map_cam)
        if dt >= c.get('recovery_m', math.inf) or da >= c.get('recovery_deg', math.inf):
            hint = self.recovery_hint
            if inliers < c['strong_inliers'] and (hint is None or now - hint[1] > 3.0 or not self._consistent([hint[0], cand], T_odom_cam)):
                self.recovery_hint = (cand, now)
                self.last_event = f'large discrepancy: checking second fix ({dt:.2f}m {da:.1f}deg)'
                return False
            self.start_recovery(f'large discrepancy ({dt:.2f}m {da:.1f}deg)')
            return False
        self.recovery_hint = None
        if dt < c['gate_m'] and da < c['gate_deg']:
            a = c['blend'] * min(1.0, inliers / float(c['strong_inliers']))
            self.T = _blend(self.T, cand, max(a, 0.05))
            self.pending = []
            self.last_update, self.n_updates = now, self.n_updates + 1
            self.last_event = 'update (d=%.2fm %.1fdeg)' % (dt, da)
            return True
        self.pending.append(cand)
        self.pending = self.pending[-3:]
        self.last_event = 'gated (d=%.2fm %.1fdeg)' % (dt, da)
        if len(self.pending) == 3 and self._consistent(self.pending, T_odom_cam):
            return self._commit(self.pending[-1], 'jump accepted', now)
        return False

    def refine_from_landmarks(self, T_map_cam, T_odom_cam):
        if self.T is None or self.recovering or not camera_height_ok(T_map_cam, self.cfg.get('camera_height_m')):
            return False
        distance, angle = _diff(self.T @ T_odom_cam, T_map_cam)
        if distance >= self.cfg['consistent_m'] or angle >= self.cfg['consistent_deg']:
            return False
        candidate = T_map_cam @ se3.inv_T(T_odom_cam)
        self.T = _blend(self.T, candidate, self.cfg['blend'])
        return True

    def age(self):
        return None if self.last_update is None else self.clock() - self.last_update
