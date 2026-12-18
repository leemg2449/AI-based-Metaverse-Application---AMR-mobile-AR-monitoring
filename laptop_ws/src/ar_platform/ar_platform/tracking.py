import math

import numpy as np

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def resample_path(xy, step=0.05):
    xy = np.asarray(xy, dtype=float)
    if len(xy) < 2:
        return xy.copy()
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-6])
    xy = xy[keep]
    if len(xy) < 2:
        return xy.copy()
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    n = max(2, int(math.ceil(s[-1] / step)) + 1)
    si = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(si, s, xy[:, 0]), np.interp(si, s, xy[:, 1])], axis=1)

class PathTracker:
    def __init__(self, xy):
        self.xy = np.asarray(xy, dtype=float)
        d = np.diff(self.xy, axis=0)
        self.seg_len = np.linalg.norm(d, axis=1)
        self.seg_dir = d / np.maximum(self.seg_len[:, None], 1e-9)
        self.seg_yaw = np.arctan2(d[:, 1], d[:, 0])
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.s[-1])
        self.hint = None

    def point_at(self, s):
        s = min(max(s, 0.0), self.length)
        return np.array([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])])

    def _project(self, p, i0, i1):
        a = self.xy[i0:i1]
        d = self.seg_dir[i0:i1]
        L = self.seg_len[i0:i1]
        ap = p[None, :] - a
        t = np.clip((ap * d).sum(axis=1), 0.0, L)
        proj = a + d * t[:, None]
        dist = np.linalg.norm(p[None, :] - proj, axis=1)
        k = int(np.argmin(dist))
        return i0 + k, float(t[k]), proj[k], float(dist[k])

    def query(self, x, y, yaw, lookahead=0.8, back=2.0, ahead=5.0):
        if len(self.xy) < 2:
            return None
        p = np.array([x, y], dtype=float)
        nseg = len(self.seg_len)
        if self.hint is None:
            i, t, proj, dist = self._project(p, 0, nseg)
        else:
            s_h = self.s[self.hint]
            i0 = int(np.searchsorted(self.s, s_h - back, side='left'))
            i1 = int(np.searchsorted(self.s, s_h + ahead, side='right'))
            i0, i1 = max(0, min(i0, nseg - 1)), max(i0 + 1, min(i1, nseg))
            i, t, proj, dist = self._project(p, i0, i1)
            if dist > 1.5:
                i, t, proj, dist = self._project(p, 0, nseg)
        self.hint = i
        d = self.seg_dir[i]
        rel = p - self.xy[i]
        lat = float(d[0] * rel[1] - d[1] * rel[0])
        head = float(wrap(yaw - self.seg_yaw[i]))
        s_now = float(self.s[i] + t)
        tgt = self.point_at(s_now + lookahead)
        return {'idx': i, 'proj': [float(proj[0]), float(proj[1])], 'lat_err': lat, 'head_err': head, 's': s_now, 'length': self.length, 'progress': s_now / self.length if self.length > 0 else 1.0, 'remaining': self.length - s_now, 'target': [float(tgt[0]), float(tgt[1])]}
