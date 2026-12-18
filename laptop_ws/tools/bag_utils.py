import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

TYPESTORE = get_typestore(Stores.ROS2_HUMBLE)

_DT = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16, 5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64}

def list_topics(bag):
    with Reader(bag) as r:
        return {c.topic: (c.msgtype, c.msgcount) for c in r.connections}

def iter_msgs(bag, topics):
    topics = set(topics)
    with Reader(bag) as r:
        conns = [c for c in r.connections if c.topic in topics]
        if not conns:
            raise RuntimeError('none of %s in bag %s (has: %s)' % (topics, bag, [c.topic for c in r.connections]))
        for conn, t, raw in r.messages(connections=conns):
            yield conn.topic, t, TYPESTORE.deserialize_cdr(raw, conn.msgtype)

def stamp_sec(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

def cloud_xyz(msg):
    f = {x.name: x for x in msg.fields}
    dt = np.dtype({'names': ['x', 'y', 'z'], 'formats': [np.dtype(_DT[f[k].datatype]).newbyteorder('>' if msg.is_bigendian else '<') for k in 'xyz'], 'offsets': [f[k].offset for k in 'xyz'], 'itemsize': msg.point_step})
    buf = np.ndarray((msg.height, msg.width), dtype=dt, buffer=np.asarray(msg.data, dtype=np.uint8), strides=(msg.row_step, msg.point_step))
    P = np.stack([buf[k].ravel() for k in 'xyz'], axis=1).astype(np.float64)
    ok = np.isfinite(P).all(1) & (np.abs(P).sum(1) > 1e-6)
    return P[ok]

def image_to_np(msg):
    h, w, step = msg.height, msg.width, msg.step
    data = np.asarray(msg.data, dtype=np.uint8)
    enc = msg.encoding.lower()
    if enc in ('rgb8', 'bgr8'):
        img = data.reshape(h, step)[:, :w * 3].reshape(h, w, 3)
        return img[:, :, ::-1].copy() if enc == 'rgb8' else img.copy()
    if enc in ('mono8', '8uc1'):
        return data.reshape(h, step)[:, :w].copy()
    if enc in ('16uc1', 'mono16'):
        arr = data.reshape(h, step).view(np.uint16 if not msg.is_bigendian else '>u2')
        return arr[:, :w].astype(np.uint16)
    if enc == '32fc1':
        arr = data.reshape(h, step).view(np.float32)[:, :w]
        return (arr * 1000.0).astype(np.uint16)
    raise ValueError('unsupported encoding %s' % msg.encoding)

def rgbd_frames(bag, color_topic, depth_topic, info_topic):
    from collections import deque

    names = (color_topic, depth_topic, info_topic)
    topics = list_topics(bag)
    for name in names:
        if name not in topics or not topics[name][1]:
            raise ValueError(f'{name} is missing or empty in {bag}')

    pending = deque(maxlen=30)
    depth = deque(maxlen=15)
    intrinsics = None

    def pairs(flush=False):
        if not depth or intrinsics is None:
            return
        K, D, size = intrinsics
        newest = max(stamp for stamp, _ in depth)
        while pending and (flush or newest >= pending[0][0] + 0.02):
            stamp, msg = pending.popleft()
            nearest, depth_msg = min(depth, key=lambda item: abs(item[0] - stamp))
            if abs(nearest - stamp) > 0.04:
                continue
            if (msg.width, msg.height) != size or (depth_msg.width, depth_msg.height) != size:
                raise ValueError('RGB, aligned depth and camera_info sizes differ')
            yield stamp, image_to_np(msg), image_to_np(depth_msg), K, D

    for topic, _, msg in iter_msgs(bag, names):
        if topic == info_topic:
            if intrinsics is None:
                K = np.asarray(msg.k, dtype=float).reshape(3, 3)
                D = np.asarray(msg.d, dtype=float)
                if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
                    raise ValueError('Invalid camera_info intrinsics')
                if np.any(D) and msg.distortion_model not in ('plumb_bob', 'rational_polynomial'):
                    raise ValueError(f'Unsupported colour distortion model: {msg.distortion_model}')
                intrinsics = K, D, (msg.width, msg.height)
        elif topic == depth_topic:
            depth.append((stamp_sec(msg), msg))
        else:
            pending.append((stamp_sec(msg), msg))
        yield from pairs()
    yield from pairs(flush=True)
