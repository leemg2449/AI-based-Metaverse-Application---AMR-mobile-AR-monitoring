from collections import deque

from ar_localizer.align import Aligner, camera_height_ok
from ar_localizer.features import FeatureModels
from ar_localizer.map_landmarks import MapLandmarkTracker
from ar_localizer.reloc import Relocalizer, VisualDB
from run_ar import color_tracked_pose, rot_deg

class ProjectLocalizer:
    def __init__(self, cfg, db_path, intrinsics):
        self.cfg = cfg
        self.K = intrinsics
        self.time_s = 0.0
        self.aligner = Aligner(cfg['align'], clock=lambda: self.time_s)
        self.bounds = cfg['align'].get('camera_height_m')
        db = VisualDB(str(db_path))
        if db.meta.get('coordinate_frame') != 'map':
            raise ValueError('Expected the recording snapshot visual DB in the map frame')
        models = FeatureModels(device=cfg['device'], max_kpts=cfg['reloc']['max_kpts'], retrieval=db.retrieval)
        self.reloc = Relocalizer(db, models, cfg['reloc'], camera_height=self.bounds)
        self.landmarks = MapLandmarkTracker(intrinsics)
        self.history = deque(maxlen=120)
        self.lost = 0
        self.next_reloc_s = 0.0
        self.last_query_ns = -1
        self.last_result = None
        self.last_map_fix = False

    def update(self, stamp, elapsed_s, vio_pose, color, T_ir1_color):
        self.time_s = elapsed_s
        self.last_result = None
        self.last_map_fix = False
        if vio_pose is None:
            self.lost += 1
            if self.lost == self.cfg['vio']['lost_frames_reinit']:
                self.aligner.vio_lost()
                self.landmarks.reset()
                self.history.clear()
                self.next_reloc_s = elapsed_s
            return None

        self.lost = 0
        self.history.append((stamp, vio_pose))
        align = self.aligner
        T_odom_color_live = vio_pose @ T_ir1_color
        if align.T is not None and not camera_height_ok(align.T @ T_odom_color_live, self.bounds):
            align.start_recovery('camera height outside range', invalidate=True)
            self.landmarks.reset()
            self.next_reloc_s = elapsed_s

        if color is not None:
            t_color, bgr = color
            color_pose = color_tracked_pose(self.history, t_color)
            if color_pose is not None:
                self._use_color(t_color, bgr, color_pose @ T_ir1_color)

        if align.T is not None and not align.recovering:
            result = align.T @ T_odom_color_live
            if camera_height_ok(result, self.bounds):
                return result
        return None

    def _use_color(self, stamp, bgr, T_odom_color):
        align = self.aligner
        cfg = self.cfg['reloc']
        if len(self.history) >= 4:
            ta, A = self.history[-4]
            tb, B = self.history[-1]
            angular_speed = rot_deg(A[:3, :3].T @ B[:3, :3]) / max(1e-3, (tb - ta) / 1e9)
        else:
            angular_speed = 0.0
        if(stamp > self.last_query_ns and self.time_s >= self.next_reloc_s and angular_speed < cfg['max_rot_speed_dps']):
            global_search = align.T is None or align.recovering
            prior = None if global_search else align.T @ T_odom_color
            r = self.reloc.localize(bgr, self.K, prior, recovering=global_search)
            self.last_query_ns = stamp
            self.next_reloc_s = self.time_s + cfg['period_s']
            self.last_result = r
            if r['ok']:
                was_recovering = align.recovering
                if align.update(r['T_map_cam'], T_odom_color, r['inliers'], global_fix=global_search, recovery_quality=r.get('recovery_quality', False)):
                    self.last_map_fix = True
                    self.landmarks.seed(stamp, bgr, r['inlier_map_points'], r['inlier_pixels'])
                elif align.recovering and not was_recovering:
                    self.landmarks.reset()
                    self.next_reloc_s = self.time_s
        if align.T is not None and not align.recovering:
            tracked = self.landmarks.track(stamp, bgr)
            if tracked is not None and not align.refine_from_landmarks(tracked[0], T_odom_color):
                self.landmarks.reset()
