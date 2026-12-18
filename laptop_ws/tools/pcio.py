import numpy as np

_PLY_T = {'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1', 'short': 'i2', 'int16': 'i2', 'ushort': 'u2', 'uint16': 'u2', 'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4', 'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8'}

def read_ply_xyz(path):
    with open(path, 'rb') as f:
        if f.readline().strip() != b'ply':
            raise ValueError('not a PLY file')
        fmt, elems, cur = None, [], None
        while True:
            line = f.readline().decode('ascii', 'replace').strip()
            if line.startswith('format'):
                fmt = line.split()[1]
            elif line.startswith('element'):
                _, name, cnt = line.split()
                cur = {'name': name, 'count': int(cnt), 'props': []}
                elems.append(cur)
            elif line.startswith('property'):
                parts = line.split()
                if parts[1] == 'list':
                    raise ValueError('list properties before vertex data are not supported')
                cur['props'].append((parts[2], _PLY_T[parts[1]]))
            elif line == 'end_header':
                break
        vert = next(e for e in elems if e['name'] == 'vertex')
        if elems[0] is not vert:
            raise ValueError('vertex must be the first element')
        n = vert['count']
        if fmt == 'ascii':
            names = [p[0] for p in vert['props']]
            A = np.loadtxt(f, max_rows=n, ndmin=2)
            cols = [names.index(k) for k in 'xyz']
            return A[:, cols].astype(np.float64)
        endian = '<' if fmt == 'binary_little_endian' else '>'
        dt = np.dtype([(name, endian + t) for name, t in vert['props']])
        data = np.frombuffer(f.read(dt.itemsize * n), dtype=dt, count=n)
        return np.stack([data['x'], data['y'], data['z']], 1).astype(np.float64)

def write_pcd_xyz(path, P):
    P = np.asarray(P, dtype=np.float32)
    hdr = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n' 'COUNT 1 1 1\nWIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n' % (len(P), len(P)))
    with open(path, 'wb') as f:
        f.write(hdr.encode('ascii'))
        f.write(P.tobytes())
