import numpy as np

_DTYPE = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16, 5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64}

def cloud_to_xyz(msg):
    fields = {f.name: f for f in msg.fields}
    for name in ('x', 'y', 'z'):
        if name not in fields:
            raise ValueError('PointCloud2 has no field %s' % name)
    n = msg.width * msg.height
    if n == 0:
        return np.zeros((0, 3), np.float32)
    dtype = np.dtype({'names': ['x', 'y', 'z'], 'formats': [_DTYPE[fields[k].datatype] for k in ('x', 'y', 'z')], 'offsets': [fields[k].offset for k in ('x', 'y', 'z')], 'itemsize': msg.point_step})
    buf = np.frombuffer(bytes(msg.data), dtype=dtype, count=n)
    xyz = np.empty((n, 3), np.float32)
    xyz[:, 0] = buf['x']
    xyz[:, 1] = buf['y']
    xyz[:, 2] = buf['z']
    ok = np.isfinite(xyz).all(axis=1) & (np.abs(xyz).sum(axis=1) > 1e-6)
    return xyz[ok]

def voxel_downsample(P, voxel):
    if len(P) == 0 or voxel <= 0:
        return P
    keys = np.floor(P / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return P[np.sort(idx)]
