import numpy as np

from . import se3

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

class ScaledProjection:
    def __init__(self, occlusion, size):
        self.occlusion = occlusion
        self.W, self.H = size
        self.scale = np.array([self.W / occlusion.W, self.H / occlusion.H])

    def visible(self, points, camera):
        uv, depth, front, visible = self.occlusion.visible(points, camera)
        return uv * self.scale, depth, front, visible

class OcclusionTester:
    def __init__(self, occ_points_map, K_color, size, cfg, device='cuda'):
        self.cfg = cfg
        self.np_mode = torch is None or device == 'numpy'
        P = np.asarray(occ_points_map, np.float32)
        if self.np_mode:
            self.P = P
        else:
            self.dev = torch.device(device)
            self.P = torch.from_numpy(P).to(self.dev)
        self.K = K_color
        self.W, self.H = size
        self.s = int(cfg.get('map_scale', 4))
        self.Ws, self.Hs = self.W // self.s, self.H // self.s
        self.map_depth = None
        self.live = None

    def render_map(self, T_color_map):
        if self.np_mode:
            return self._render_map_np(T_color_map)
        with torch.no_grad():
            return self._render_map_torch(T_color_map)

    def _render_map_np(self, T_color_map):
        Pc = self.P @ T_color_map[:3, :3].T.astype(np.float32) + T_color_map[:3, 3].astype(np.float32)
        z = Pc[:, 2]
        m = (z > 0.1) & (z < self.cfg.get('map_max_depth', 30.0))
        Pc, z = Pc[m], z[m]
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        u = np.floor((fx * Pc[:, 0] / z + cx) / self.s).astype(np.int64)
        v = np.floor((fy * Pc[:, 1] / z + cy) / self.s).astype(np.int64)
        ok = (u >= 0) & (u < self.Ws) & (v >= 0) & (v < self.Hs)
        D = np.full(self.Hs * self.Ws, 1e4, np.float32)
        np.minimum.at(D, v[ok] * self.Ws + u[ok], z[ok])
        D = D.reshape(self.Hs, self.Ws)
        k = int(self.cfg.get('map_splat', 3))
        import cv2
        D = cv2.erode(D, np.ones((k, k), np.uint8))
        self.map_depth = D
        return D

    def _render_map_torch(self, T_color_map):
        R = torch.from_numpy(T_color_map[:3, :3].astype(np.float32)).to(self.dev)
        t = torch.from_numpy(T_color_map[:3, 3].astype(np.float32)).to(self.dev)
        Pc = self.P @ R.T + t
        z = Pc[:, 2]
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        m = (z > 0.1) & (z < self.cfg.get('map_max_depth', 30.0))
        Pc, z = Pc[m], z[m]
        u = ((fx * Pc[:, 0] / z + cx) / self.s).floor().long()
        v = ((fy * Pc[:, 1] / z + cy) / self.s).floor().long()
        ok = (u >= 0) & (u < self.Ws) & (v >= 0) & (v < self.Hs)
        u, v, z = u[ok], v[ok], z[ok]
        big = 1e4
        D = torch.full((self.Hs * self.Ws,), big, device=self.dev)
        D.scatter_reduce_(0, v * self.Ws + u, z, reduce='amin', include_self=True)
        D = D.view(1, 1, self.Hs, self.Ws)
        k = int(self.cfg.get('map_splat', 3))
        D = -F.max_pool2d(-D, kernel_size=k, stride=1, padding=k // 2)
        self.map_depth = D[0, 0].cpu().numpy()
        return self.map_depth

    def set_live(self, depth_u16, depth_scale, K_depth, T_ir1_color, T_map_color):
        self.live = None
        if depth_u16 is None:
            return
        self.live = (depth_u16.astype(np.float32) * depth_scale, K_depth, T_ir1_color, T_map_color)

    def visible(self, P_map, T_map_color):
        P_map = np.asarray(P_map, dtype=np.float64).reshape(-1, 3)
        T_cm = se3.inv_T(T_map_color)
        Pc = se3.transform_points(T_cm, P_map)
        z = Pc[:, 2]
        in_front = z > self.cfg.get('near_clip', 0.15)
        zz = np.where(in_front, z, 1.0)
        uv = np.stack([self.K[0, 0] * Pc[:, 0] / zz + self.K[0, 2], self.K[1, 1] * Pc[:, 1] / zz + self.K[1, 2]], 1)
        vis = in_front.copy()

        c = self.cfg
        if self.map_depth is not None:
            us = np.clip((uv[:, 0] / self.s).astype(int), 0, self.Ws - 1)
            vs = np.clip((uv[:, 1] / self.s).astype(int), 0, self.Hs - 1)
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < self.W) & (uv[:, 1] >= 0) & (uv[:, 1] < self.H)
            dm = self.map_depth[vs, us]
            occl_map = inside & (dm < z - (c.get('map_margin', 0.12) + c.get('map_margin_rel', 0.02) * z))
            vis &= ~occl_map

        if self.live is not None:
            D, Kd, T_ir1_color, T_map_color_live = self.live
            Hd, Wd = D.shape
            Pd = se3.transform_points(T_ir1_color, Pc)
            zd = Pd[:, 2]
            okz = zd > 0.15
            zdd = np.where(okz, zd, 1.0)
            ud = (Kd[0, 0] * Pd[:, 0] / zdd + Kd[0, 2]).astype(int)
            vd = (Kd[1, 1] * Pd[:, 1] / zdd + Kd[1, 2]).astype(int)
            ins = okz & (ud >= 1) & (ud < Wd - 1) & (vd >= 1) & (vd < Hd - 1)
            ud, vd = np.clip(ud, 1, Wd - 2), np.clip(vd, 1, Hd - 2)
            win = np.stack([D[vd + dv, ud + du] for dv in (-1, 0, 1) for du in (-1, 0, 1)], 1)
            win = np.where(win > 0, win, np.inf)
            dl = np.sort(win, axis=1)[:, 4]
            valid = ins & np.isfinite(dl) & (dl < c.get('live_max_depth', 6.0))
            margin = c.get('live_margin', 0.08) + c.get('live_margin_rel', 0.03) * zd
            closer = valid & (dl < zd - margin)
            if closer.any():
                Kd_inv = np.linalg.inv(Kd)
                rays = (Kd_inv @ np.stack([ud, vd, np.ones_like(ud)], 0).astype(np.float64)).T
                Po_ir1 = rays * np.where(np.isfinite(dl), dl, 0.0)[:, None]
                T_map_ir1 = T_map_color_live @ se3.inv_T(T_ir1_color)
                z_occ = se3.transform_points(T_map_ir1, Po_ir1)[:, 2]
                closer &= z_occ > c.get('floor_margin', 0.06)
            vis &= ~closer
        return uv, z, in_front, vis
