import math

import numpy as np

PLY_TYPES = {'char': 'i1', 'uchar': 'u1', 'short': 'i2', 'ushort': 'u2', 'int': 'i4', 'uint': 'u4', 'float': 'f4', 'double': 'f8', 'int8': 'i1', 'uint8': 'u1', 'int16': 'i2', 'uint16': 'u2', 'int32': 'i4', 'uint32': 'u4', 'float32': 'f4', 'float64': 'f8'}

def load_xy(path):
    with path.open('rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError('PLY 파일이 아닙니다.')
        encoding = None
        element = None
        count = 0
        fields = []
        for line in stream:
            parts = line.decode('ascii').split()
            if not parts:
                continue
            if parts[0] == 'end_header':
                break
            if parts[0] == 'format':
                encoding = parts[1]
            elif parts[0] == 'element':
                element = parts[1]
                if element == 'vertex':
                    count = int(parts[2])
                elif not fields and int(parts[2]):
                    raise ValueError('PLY의 첫 데이터 요소는 vertex여야 합니다.')
            elif parts[0] == 'property' and element == 'vertex':
                if len(parts) != 3 or parts[1] not in PLY_TYPES:
                    raise ValueError('지원하지 않는 PLY vertex 속성입니다.')
                fields.append((parts[2], PLY_TYPES[parts[1]]))
        else:
            raise ValueError('PLY 헤더가 끝나지 않았습니다.')
        names = [name for name, _ in fields]
        if count <= 0 or 'x' not in names or 'y' not in names:
            raise ValueError('PLY에 표시할 XY 좌표가 없습니다.')
        if encoding in ('binary_little_endian', 'binary_big_endian'):
            endian = '<' if encoding == 'binary_little_endian' else '>'
            vertices = np.fromfile(stream, dtype=np.dtype(fields).newbyteorder(endian), count=count)
            xy = np.column_stack((vertices['x'], vertices['y']))
        elif encoding == 'ascii':
            xy = np.loadtxt(stream, max_rows=count, usecols=(names.index('x'), names.index('y')), ndmin=2)
        else:
            raise ValueError('지원하지 않는 PLY 인코딩입니다.')
    if len(xy) != count:
        raise ValueError('PLY의 vertex 데이터가 잘렸습니다.')
    xy = xy[np.isfinite(xy).all(axis=1)]
    if not len(xy):
        raise ValueError('PLY에 유효한 XY 좌표가 없습니다.')
    return xy.astype(np.float64, copy=False)

class TopView:
    def __init__(self, points):
        self.points = points
        self.low = points.min(axis=0)
        self.high = points.max(axis=0)
        self.cx, self.cy = (self.low + self.high) / 2
        self.scale = 1.0

    def fit(self, width, height):
        self.cx, self.cy = (self.low + self.high) / 2
        dx, dy = self.high - self.low
        self.scale = min(max(width - 60, 1) / max(dx, 0.1), max(height - 60, 1) / max(dy, 0.1))

    def screen(self, x, y, width, height):
        return (x - self.cx) * self.scale + width / 2, (self.cy - y) * self.scale + height / 2

    def world(self, px, py, width, height):
        return self.cx + (px - width / 2) / self.scale, self.cy - (py - height / 2) / self.scale

    def zoom(self, px, py, width, height, factor):
        x, y = self.world(px, py, width, height)
        self.scale = min(2000.0, max(0.01, self.scale * factor))
        self.cx = x - (px - width / 2) / self.scale
        self.cy = y + (py - height / 2) / self.scale

    def raster(self, width, height):
        x, y = self.screen(self.points[:, 0], self.points[:, 1], width, height)
        visible = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        rgb = np.empty((height, width, 3), dtype=np.uint8)
        rgb[:] = (19, 26, 35)
        rgb[y[visible].astype(np.intp), x[visible].astype(np.intp)] = (152, 169, 184)
        return rgb

    def grid_step(self):
        target = 90 / self.scale
        base = 10 ** math.floor(math.log10(target))
        return next(base * unit for unit in (1, 2, 5, 10) if base * unit >= target)
