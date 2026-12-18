import numpy as np

import cuvslam

from . import se3

def _pose(T):
    q = se3.rot_to_quat(T[:3, :3])
    t = T[:3, 3]
    try:
        return cuvslam.Pose(rotation=[float(v) for v in q], translation=[float(v) for v in t])
    except TypeError:
        p = cuvslam.Pose()
        p.rotation = [float(v) for v in q]
        p.translation = [float(v) for v in t]
        return p

def _T(pose):
    pose = getattr(pose, 'pose', pose)
    return se3.make_T(se3.quat_to_rot(list(pose.rotation)), list(pose.translation))

def _set(obj, name, value):
    if hasattr(obj, name):
        setattr(obj, name, value)
        return True
    return False

def _enum(*paths):
    for p in paths:
        obj = cuvslam
        try:
            for part in p.split('.'):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError('none of %s found in cuvslam' % (paths,))

class StereoVIO:
    def __init__(self, rig, cfg, *, native_slam=False):
        w, h = rig.size
        cams = []
        for K, T_rig_cam in ((rig.K_ir, np.eye(4)), (rig.K_ir_right, rig.T_ir1_ir2)):
            c = cuvslam.Camera()
            c.size = (w, h)
            c.focal = (float(K[0, 0]), float(K[1, 1]))
            c.principal = (float(K[0, 2]), float(K[1, 2]))
            c.rig_from_camera = _pose(T_rig_cam)
            cams.append(c)
        imus = []
        self.use_imu = bool(cfg.get('use_imu', True)) and rig.use_imu
        if self.use_imu:
            imu = cuvslam.ImuCalibration()
            imu.rig_from_imu = _pose(rig.T_ir1_imu)
            imu.gyroscope_noise_density = float(cfg['gyro_noise_density'])
            imu.gyroscope_random_walk = float(cfg['gyro_random_walk'])
            imu.accelerometer_noise_density = float(cfg['accel_noise_density'])
            imu.accelerometer_random_walk = float(cfg['accel_random_walk'])
            imu.frequency = float(rig.imu_frequency)
            imus.append(imu)
        try:
            r = cuvslam.Rig()
            r.cameras = cams
            r.imus = imus
        except TypeError:
            r = cuvslam.Rig(cams, imus)

        mode_name = 'Inertial' if self.use_imu else 'Multicamera'
        mode = getattr(_enum('Tracker.OdometryMode', 'Odometry.OdometryMode'), mode_name)
        oc = _enum('Tracker.OdometryConfig', 'Odometry.Config')()
        _set(oc, 'odometry_mode', mode)
        _set(oc, 'async_sba', False)
        _set(oc, 'use_gpu', True)
        _set(oc, 'use_motion_model', True)
        _set(oc, 'use_denoising', bool(cfg.get('denoising', False)))
        _set(oc, 'rectified_stereo_camera', True)
        _set(oc, 'enable_final_landmarks_export', False)
        if native_slam:
            sc = cuvslam.Tracker.SlamConfig(use_gpu=True, sync_mode=True)
            self.tracker = cuvslam.Tracker(r, oc, sc)
        else:
            self.tracker = cuvslam.Tracker(r, oc)
        self.last_slam_pose = None
        self.lost = 0
        self.last_input_ns = -1
        self.skipped_imu = 0
        print('[vio] cuVSLAM %s mode, %d cameras, %d imu' % (mode_name, len(cams), len(imus)))

    def add_imu(self, t_ns, acc, gyr):
        t_ns = int(t_ns)
        if t_ns <= self.last_input_ns:
            self.skipped_imu += 1
            if self.skipped_imu == 1:
                print(f'[vio] skipping late or duplicate IMU sample: {t_ns} <= {self.last_input_ns}')
            return
        m = cuvslam.ImuMeasurement()
        m.timestamp_ns = t_ns
        m.linear_accelerations = [float(v) for v in acc]
        m.angular_velocities = [float(v) for v in gyr]
        self.tracker.register_imu_measurement(0, m)
        self.last_input_ns = t_ns

    def track(self, t_ns, ir1, ir2):
        t_ns = int(t_ns)
        if t_ns <= self.last_input_ns:
            return None
        res = self.tracker.track(t_ns, [ir1, ir2])
        self.last_input_ns = t_ns
        slam_pose = res[1] if isinstance(res, tuple) and len(res) > 1 else None
        self.last_slam_pose = _T(slam_pose) if slam_pose is not None else None
        est = res[0] if isinstance(res, tuple) else res
        if hasattr(est, 'is_valid') and not est.is_valid:
            est = None
        wfr = None
        if est is not None:
            wfr = getattr(est, 'world_from_rig', None)
            if wfr is None and hasattr(est, 'pose'):
                wfr = est.pose
        if wfr is None:
            self.lost += 1
            return None
        return _T(wfr)
