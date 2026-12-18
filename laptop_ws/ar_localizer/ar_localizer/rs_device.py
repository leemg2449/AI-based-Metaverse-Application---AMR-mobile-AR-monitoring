import queue
import threading
import time
from collections import deque

import numpy as np
import pyrealsense2 as rs

from . import se3

def _extr_to_T(e):
    R = np.array(e.rotation, dtype=float).reshape(3, 3).T
    return se3.make_T(R, np.array(e.translation, dtype=float))

def _K(intr):
    return np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])

class RealSenseBusyError(RuntimeError):
    pass

class RealSenseRig:
    def __init__(self, cfg, record_path=None, raw_streams=None):
        self.cfg = cfg
        self.raw_streams = raw_streams
        self.raw_keys = {}
        w, h, fps = cfg['width'], cfg['height'], cfg['fps']
        context = rs.context()
        serial = cfg.get('serial')
        if serial:
            connected = [dev.get_info(rs.camera_info.serial_number) for dev in context.query_devices() if dev.supports(rs.camera_info.serial_number)]
            if serial not in connected:
                raise RuntimeError(f'RealSense {serial} not found. Connected serials: {", ".join(connected) or "none"}')
        self.pipe = rs.pipeline(context)
        c = rs.config()
        if serial:
            c.enable_device(serial)
        c.enable_stream(rs.stream.infrared, 1, w, h, rs.format.y8, fps)
        c.enable_stream(rs.stream.infrared, 2, w, h, rs.format.y8, fps)
        c.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        c.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        self.use_imu = bool(cfg.get('use_imu', True))
        if self.use_imu:
            c.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, int(cfg.get('accel_hz', 0)))
            c.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, int(cfg.get('gyro_hz', 200)))
            wrapper = rs.pipeline_wrapper(self.pipe)
            if not c.can_resolve(wrapper):
                c.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, 0)
                c.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, 0)
                if not c.can_resolve(wrapper):
                    c.disable_stream(rs.stream.accel)
                    c.disable_stream(rs.stream.gyro)
                    self.use_imu = False
        if raw_streams is not None and not self.use_imu:
            raise RuntimeError('Raw ROS recording requires active RealSense accel and gyro streams.')
        if record_path is not None:
            c.enable_record_to_file(record_path)

        self.frames = queue.Queue(maxsize=3)
        self.imu = queue.Queue()
        self.lock = threading.Lock()
        self.recent_colors = deque(maxlen=8)
        self.last_frame_ns = None
        self.non_monotonic_frames = 0
        self.dropped = 0
        try:
            profile = self.pipe.start(c, self._callback)
        except RuntimeError as exc:
            if 'errno=16' in str(exc) or 'device or resource busy' in str(exc).lower():
                raise RealSenseBusyError(f'RealSense {serial or "auto"} 사용 중입니다. ' '맵핑 센서 실행 창의 realsense2_camera 또는 realsense-viewer를 종료한 뒤 다시 실행하세요. ' '노트북 터미널에서 fuser -v /dev/video* 로 확인할 수 있습니다.') from exc
            raise RuntimeError(f'RealSense {serial or "auto"}: {w}x{h}@{fps}, stereo IR + depth + color, ' f'IMU={self.use_imu}: {exc}') from exc
        if record_path is not None:
            print(f'[rs] recording raw streams -> {record_path}', flush=True)

        dev = profile.get_device()
        self.serial = dev.get_info(rs.camera_info.serial_number)
        ds = dev.first_depth_sensor()
        if ds.supports(rs.option.emitter_enabled):
            ds.set_option(rs.option.emitter_enabled, 1 if cfg.get('emitter', False) else 0)
        self.depth_scale = ds.get_depth_scale()

        p_col = profile.get_stream(rs.stream.color).as_video_stream_profile()
        p_dep = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        self.K_depth = _K(p_dep.get_intrinsics())
        ci = p_col.get_intrinsics()
        self.K_color = _K(ci)
        self.color_coeffs = list(ci.coeffs)
        self.size = (w, h)
        self.T_depth_color = _extr_to_T(p_col.get_extrinsics_to(p_dep))
        p_ir1 = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        p_ir2 = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        self.K_ir = _K(p_ir1.get_intrinsics())
        self.K_ir_right = _K(p_ir2.get_intrinsics())
        self.T_ir1_ir2 = _extr_to_T(p_ir2.get_extrinsics_to(p_ir1))
        self.T_ir1_color = _extr_to_T(p_col.get_extrinsics_to(p_ir1))
        self.T_ir1_imu = np.eye(4)
        if self.use_imu:
            p_acc = profile.get_stream(rs.stream.accel)
            self.T_ir1_imu = _extr_to_T(p_acc.get_extrinsics_to(p_ir1))
            p_gyro = profile.get_stream(rs.stream.gyro)
            self.imu_frequency = p_gyro.fps()
            print(f'[rs] IMU: accel={p_acc.fps()} Hz, gyro={self.imu_frequency} Hz')
        elif cfg.get('use_imu', True):
            print('[rs] IMU streams unavailable; using stereo tracking')
        if raw_streams is not None:
            self.raw_calibration = {'serial': self.serial, 'depth_scale_m_per_unit': self.depth_scale, 'video': {}, 'T_ir1_color': self.T_ir1_color.tolist(), 'T_ir1_ir2': self.T_ir1_ir2.tolist(), 'T_depth_color': self.T_depth_color.tolist(), 'T_ir1_accel': self.T_ir1_imu.tolist(), 'T_ir1_gyro': _extr_to_T(p_gyro.get_extrinsics_to(p_ir1)).tolist(), 'accel_hz': p_acc.fps(), 'gyro_hz': p_gyro.fps(), 'timestamp_note': 'Raw stream headers are the RealSense frame timestamps in nanoseconds.'}
            for name, stream in (('color', p_col), ('depth', p_dep), ('infra1', p_ir1), ('infra2', p_ir2)):
                intr = stream.get_intrinsics()
                self.raw_calibration['video'][name] = {'frame_id': f'camera_{name}_optical_frame', 'width': intr.width, 'height': intr.height, 'fps': stream.fps(), 'K': _K(intr).tolist(), 'D': list(intr.coeffs), 'distortion_model': str(intr.model)}
        print('[rs] %s serial=%s  stereo baseline=%.4f m  K_color fx=%.1f  depth_scale=%g  emitter=%s' % (dev.get_info(rs.camera_info.name), self.serial, self.T_ir1_ir2[0, 3], self.K_color[0, 0], self.depth_scale, cfg.get('emitter', False)), flush=True)

    def _image(self, name, frame):
        stamp = int(frame.get_timestamp() * 1e6)
        pixels = np.asanyarray(frame.get_data()).copy()
        self._record_frame(name, frame, stamp, pixels)
        return stamp, pixels

    def _record_frame(self, name, frame, stamp, payload):
        if self.raw_streams is None:
            return
        key = (frame.get_frame_number(), stamp)
        if self.raw_keys.get(name) != key:
            self.raw_keys[name] = key
            self.raw_streams.submit(name, stamp, f'camera_{name}_optical_frame', payload, frame.get_frame_timestamp_domain())

    def _callback(self, frame):
        try:
            if frame.is_frameset():
                fs = frame.as_frameset()
                col = fs.get_color_frame()
                if col:
                    stamp = int(col.get_timestamp() * 1e6)
                    with self.lock:
                        if not self.recent_colors or stamp != self.recent_colors[-1][0]:
                            _, image = self._image('color', col)
                            self.recent_colors.append((stamp, image))
                ir1, ir2 = fs.get_infrared_frame(1), fs.get_infrared_frame(2)
                dep = fs.get_depth_frame()
                if self.raw_streams is not None and (not ir1 or not ir2):
                    for name, stream in (('infra1', ir1), ('infra2', ir2), ('depth', dep)):
                        if stream:
                            self._image(name, stream)
                if not ir1 or not ir2:
                    return
                ir_stamp, left = self._image('infra1', ir1)
                _, right = self._image('infra2', ir2)
                depth_stamp, depth = self._image('depth', dep) if dep else (None, None)
                item = {'t_ns': ir_stamp, 'ir1': left, 'ir2': right, 'depth_stamp_ns': depth_stamp, 'depth': depth}
                if self.frames.full():
                    try:
                        self.frames.get_nowait()
                        self.dropped += 1
                    except queue.Empty:
                        pass
                self.frames.put_nowait(item)
            elif frame.is_motion_frame():
                mf = frame.as_motion_frame()
                d = mf.get_motion_data()
                kind = 'g' if mf.get_profile().stream_type() == rs.stream.gyro else 'a'
                stamp = int(mf.get_timestamp() * 1e6)
                xyz = (d.x, d.y, d.z)
                self.imu.put((kind, stamp, xyz))
                self._record_frame('gyro' if kind == 'g' else 'accel', mf, stamp, xyz)
            elif self.raw_streams is not None and frame.is_video_frame():
                profile = frame.get_profile()
                stream = profile.stream_type()
                if stream == rs.stream.infrared:
                    self._image(f'infra{profile.stream_index()}', frame)
                elif stream in (rs.stream.color, rs.stream.depth):
                    self._image('color' if stream == rs.stream.color else 'depth', frame)
        except Exception as e:
            print('[rs] callback error:', e)

    def get_frame(self, timeout=1.0):
        deadline = time.monotonic() + timeout
        while True:
            item = self.frames.get(timeout=max(0.0, deadline - time.monotonic()))
            stamp = item['t_ns']
            if self.last_frame_ns is None or stamp > self.last_frame_ns:
                self.last_frame_ns = stamp
                break
            self.non_monotonic_frames += 1
            if self.non_monotonic_frames == 1:
                print(f'[rs] skipping repeated or out-of-order frame: {stamp} <= {self.last_frame_ns}')
        with self.lock:
            item['color'] = min(self.recent_colors, key=lambda sample: abs(sample[0] - stamp), default=None)
        return item

    def drain_imu(self):
        out = []
        while True:
            try:
                out.append(self.imu.get_nowait())
            except queue.Empty:
                return out

    def stop(self):
        try:
            self.pipe.stop()
        except Exception:
            pass

class ImuMerger:

    def __init__(self):
        self.acc = []
        self.gyr = []
        self.last_t = -1

    def push(self, samples):
        for kind, t, v in samples:
            (self.acc if kind == 'a' else self.gyr).append((t, np.array(v, dtype=float)))
        self.acc.sort(key=lambda x: x[0])
        self.gyr.sort(key=lambda x: x[0])
        self.acc = self.acc[-200:]

    def _acc_at(self, t):
        if not self.acc:
            return None
        ts = [a[0] for a in self.acc]
        i = int(np.searchsorted(ts, t))
        if i <= 0:
            return self.acc[0][1]
        if i >= len(ts):
            return self.acc[-1][1]
        (t0, a0), (t1, a1) = self.acc[i - 1], self.acc[i]
        w = (t - t0) / max(1, t1 - t0)
        return (1 - w) * a0 + w * a1

    def pop_before(self, t_ns):
        ready = [g for g in self.gyr if g[0] < t_ns]
        self.gyr = [g for g in self.gyr if g[0] >= t_ns]
        out = []
        for t, g in ready:
            a = self._acc_at(t)
            if a is not None and t > self.last_t:
                out.append((t, a, g))
                self.last_t = t
        return out

    def latest_time(self):
        return self.gyr[-1][0] if self.gyr else self.last_t

def wait_imu(rig, merger, t_ns, timeout_s=0.02):
    t_end = time.monotonic() + timeout_s
    while True:
        merger.push(rig.drain_imu())
        if merger.latest_time() >= t_ns or time.monotonic() >= t_end:
            return
        time.sleep(0.001)
