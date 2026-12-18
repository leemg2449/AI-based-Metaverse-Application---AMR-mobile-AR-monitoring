import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

def map_digest(path):
    with Path(path).expanduser().open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def validate(points, links, start):
    if len(points) < 2 or start not in points or set(links) != set(points):
        raise ValueError('경유점 두 개 이상, 시작점, 각 경유점의 다음 지점을 지정하세요.')
    for name, xyz in points.items():
        if not name or len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            raise ValueError(f'잘못된 경유점 좌표 {name}')
        target = links[name]
        if target not in points or math.dist(xyz[:2], points[target][:2]) < 0.30:
            raise ValueError(f'{name}의 다음 지점은 수평으로 0.30 m 이상 떨어져야 합니다.')
    visited = set()
    point = start
    while point not in visited:
        visited.add(point)
        point = links[point]
    if point != start or visited != set(points):
        raise ValueError('시작점에서 모든 경유점을 거쳐 시작점으로 돌아오는 순환을 만드세요.')

def load(route_path, map_path):
    data = json.loads(Path(route_path).expanduser().read_text())
    if data['version'] != 1 or data['frame'] != 'map':
        raise ValueError('지원하는 경로 형식은 version 1, frame map입니다.')
    if data['map_sha256'] != map_digest(map_path):
        raise ValueError('경로를 편집할 때 사용한 PLY와 현재 PLY가 다릅니다.')
    validate(data['points'], data['next'], data['start'])
    return data

def save(path, data):
    path = Path(path).expanduser()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
