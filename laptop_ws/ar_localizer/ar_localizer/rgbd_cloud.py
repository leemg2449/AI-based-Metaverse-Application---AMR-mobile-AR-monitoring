import numpy as np
from builtin_interfaces.msg import Time
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

class RgbdCloud:
    def __init__(self, K_depth, K_color, size, depth_scale, stride=6):
        self.stride = stride
        self.scale = depth_scale
        self.K_color = K_color
        width, height = size
        v, u = np.mgrid[:height:stride, :width:stride]
        self.rays = np.stack(((u - K_depth[0, 2]) / K_depth[0, 0], (v - K_depth[1, 2]) / K_depth[1, 1], np.ones_like(u)), axis=-1).astype(np.float32)
        self.fields = [PointField(name=name, offset=i * 4, count=1, datatype=PointField.UINT32 if name == 'rgb' else PointField.FLOAT32) for i, name in enumerate(('x', 'y', 'z', 'rgb'))]

    @staticmethod
    def transform(T, points):
        R = T[:3, :3].astype(np.float32)
        return np.einsum('ij,kj->ik', points, R) + T[:3, 3].astype(np.float32)

    def message(self, stamp_ns, depth, bgr, T_map_depth, T_color_depth):
        if depth is None:
            return self._pack(stamp_ns, np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.uint32))
        depth = depth[::self.stride, ::self.stride].astype(np.float32) * self.scale
        if depth.shape != self.rays.shape[:2]:
            return None
        valid = (depth >= 0.25) & (depth <= 5.0)
        points = self.rays[valid] * depth[valid, None]
        color_points = self.transform(T_color_depth, points)
        front = color_points[:, 2] > 0.1
        points, color_points = points[front], color_points[front]

        height, width = bgr.shape[:2]
        K = self.K_color
        z = color_points[:, 2]
        u = np.rint(K[0, 0] * color_points[:, 0] / z + K[0, 2]).astype(np.int32)
        v = np.rint(K[1, 1] * color_points[:, 1] / z + K[1, 2]).astype(np.int32)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        if not inside.any():
            return None
        u, v, z = u[inside], v[inside], z[inside]
        pixel = v * width + u
        nearest = np.full(width * height, np.inf, dtype=np.float32)
        np.minimum.at(nearest, pixel, z)
        visible = z <= nearest[pixel] + 0.025

        xyz = self.transform(T_map_depth, points[inside][visible])
        blue, green, red = bgr[v[visible], u[visible]].astype(np.uint32).T
        return self._pack(stamp_ns, xyz, (red << 16) | (green << 8) | blue)

    def _pack(self, stamp_ns, xyz, colors):
        packed = np.empty(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', '<u4')])
        packed['x'], packed['y'], packed['z'] = xyz.T
        packed['rgb'] = colors
        sec, nanosec = divmod(int(stamp_ns), 1_000_000_000)
        return PointCloud2(header=Header(frame_id='map', stamp=Time(sec=sec, nanosec=nanosec)), height=1, width=len(packed), fields=self.fields, is_bigendian=False, point_step=packed.itemsize, row_step=packed.nbytes, data=packed.tobytes(), is_dense=True)
