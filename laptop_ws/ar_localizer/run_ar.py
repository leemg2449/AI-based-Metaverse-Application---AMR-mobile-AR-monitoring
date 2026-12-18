#!/usr/bin/env python3
import argparse
import csv
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from copy import deepcopy
from itertools import pairwise

RVIZ_ENV = os.environ.copy()

import cv2
import numpy as np
import yaml

from ar_localizer import se3
from ar_localizer.align import Aligner, camera_height_ok
from ar_localizer.map_landmarks import MapLandmarkTracker
from ar_localizer.mounted_comparison import MountedPoseComparison
from ar_localizer.occlusion import OcclusionTester, ScaledProjection
from ar_localizer.overlay import GREEN, GREY, RED, YELLOW, Overlay
from ar_localizer.ros_link import PATROL_POSE_TOPIC, RosLink
from ar_localizer.rviz_hud import add_displays

R_BODY_OPT = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)

def expand(p):
    return os.path.expanduser(p) if isinstance(p, str) else p

def rot_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))

def nearest_tracked_pose(history, stamp_ns):
    if history:
        stamp, pose = min(history, key=lambda sample: abs(sample[0] - stamp_ns))
        if abs(stamp - stamp_ns) < 50_000_000:
            return pose
    return None

def color_tracked_pose(history, stamp_ns):
    for (ta, A), (tb, B) in pairwise(reversed(history)):
        if stamp_ns == ta:
            return A
        if tb <= stamp_ns <= ta and 0 < ta - tb <= 100_000_000:
            if stamp_ns == tb:
                return B
            u = (stamp_ns - tb) / (ta - tb)
            delta, _ = cv2.Rodrigues(B[:3, :3].T @ A[:3, :3])
            rotation, _ = cv2.Rodrigues(u * delta)
            return se3.make_T(B[:3, :3] @ rotation, (1 - u) * B[:3, 3] + u * A[:3, 3])
    return nearest_tracked_pose(history, stamp_ns)

def configure_rviz_map(layout, map_path, namespace, reference):
    manager = layout['Visualization Manager']
    displays = manager['Displays']
    map_index = next(i for i, display in enumerate(displays) if display.get('Name', '').startswith(('Map', 'Existing map')) and display.get('Class') == 'rviz_default_plugins/PointCloud2')
    saved_map = displays[map_index]
    displays[:] = [display for display in displays if not display.get('Name', '').startswith('Added points (')]
    map_index = displays.index(saved_map)
    map_dir = os.path.dirname(map_path)
    map_name = os.path.basename(os.path.dirname(map_dir) if os.path.basename(map_dir) == 'map' else map_dir)
    saved_map['Name'] = f'Map ({map_name})'
    saved_map['Topic']['Value'] = f'{namespace}/map_cloud'
    if reference:
        added = deepcopy(saved_map)
        saved_map.update({'Name': 'Existing map', 'Color': '140; 152; 167', 'Color Transformer': 'FlatColor', 'Alpha': 0.48})
        saved_map['Topic']['Value'] = f'{namespace}/reference_cloud'
        added.update({'Name': f'Added points ({map_name})', 'Color': '32; 235; 245', 'Color Transformer': 'FlatColor', 'Size (Pixels)': 3})
        added['Topic']['Value'] = f'{namespace}/added_cloud'
        displays.insert(map_index + 1, added)

def configure_patrol_rviz(layout):
    manager = layout['Visualization Manager']
    for display in manager['Displays']:
        topic = display.get('Topic', {})
        if topic.get('Value') == '/ouster/points':
            display['Enabled'] = display['Value'] = False
        elif display.get('Class') == 'rviz_default_plugins/Pose' and topic.get('Value') == '/localization/pose':
            display['Name'] = 'Platform Controller Pose'
            topic['Value'] = PATROL_POSE_TOPIC
    manager['Global Options']['Frame Rate'] = 20

@contextmanager
def rviz_window(enabled, map_path=None, rgbd=False, reference_map=None, preset=None, patrol=False):
    children = []
    temporary_config = None
    child = None
    try:
        if enabled:
            config = preset or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'localization.rviz')
            has_map = map_path and os.path.isfile(map_path)
            if map_path and not has_map:
                raise FileNotFoundError(f'RViz map does not exist: {map_path}')
            namespace = f'/ar/preview/map_{uuid.uuid4().hex[:12]}'
            with open(config) as f:
                layout = yaml.safe_load(f)
            add_displays(layout)
            if patrol:
                configure_patrol_rviz(layout)
            if rgbd:
                for display in layout['Visualization Manager']['Displays']:
                    if display.get('Name') == 'Live Camera RGB-D':
                        display['Enabled'] = display['Value'] = True
            if has_map:
                configure_rviz_map(layout, map_path, namespace, reference_map)
            temporary_config = tempfile.TemporaryDirectory(prefix='amr_rviz_')
            config = os.path.join(temporary_config.name, 'platform.rviz')
            with open(config, 'w') as f:
                yaml.safe_dump(layout, f, sort_keys=False)
            env = RVIZ_ENV.copy()
            for key in ('QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_FONTDIR', 'QT_PLUGIN_PATH'):
                if 'cv2' in env.get(key, ''):
                    env.pop(key)
            command = ['rviz2', '-d', config]
            if has_map:
                publisher = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'preview_map.py')
                preview_command = [sys.executable, publisher, map_path, '--namespace', namespace]
                if reference_map:
                    preview_command += ['--reference', reference_map]
                children.append(subprocess.Popen(preview_command, env=env, start_new_session=True))
            child = subprocess.Popen(command, env=env, start_new_session=True)
            children.append(child)
            print(f'[rviz] started (PID {child.pid})', flush=True)
        yield child
    finally:
        for child in reversed(children):
            if child.poll() is not None:
                continue
            child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if temporary_config is not None:
            temporary_config.cleanup()

class RelocWorker(threading.Thread):
    def __init__(self, reloc):
        super().__init__(daemon=True)
        self.reloc = reloc
        self.jobs = queue.Queue(maxsize=1)
        self.results = queue.Queue()
        self.busy = False
        self.cancel_event = None

    def submit(self, job):
        if self.busy or self.jobs.full():
            return False
        self.busy = True
        self.cancel_event = job['cancel'] = threading.Event()
        self.jobs.put(job)
        return True

    def run(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                res = self.reloc.localize(job['bgr'], job['K'], job['prior'], recovering=job['recovering'], cancelled=job['cancel'].is_set)
            except Exception as e:
                res = {'ok': False, 'error': str(e), 'time_ms': 0, 'inliers': 0, 'n_corr': 0}
            if res is not None and not job['cancel'].is_set():
                res['job'] = job
                self.results.put(res)
            self.busy = False

    def cancel(self):
        if self.cancel_event is not None:
            self.cancel_event.set()

    def stop(self):
        self.cancel()
        self.jobs.put(None)
        self.join()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml'))
    ap.add_argument('--fullscreen', action='store_true')
    ap.add_argument('--no-reloc', action='store_true')
    ap.add_argument('--pose-only', action='store_true')
    ap.add_argument('--mounted', action='store_true')
    ap.add_argument('--rviz', action='store_true')
    ap.add_argument('--rviz-rgbd', action='store_true')
    ap.add_argument('--rviz-config')
    ap.add_argument('--preview-fps', type=float, default=20.0)
    ap.add_argument('--render-fps', type=float)
    ap.add_argument('--patrol-map-frame', choices=('current', 'unrotated'))
    ap.add_argument('--standalone-window', action='store_true')
    ap.add_argument('--demo-ar', action='store_true')
    ap.add_argument('--camera-serial')
    ap.add_argument('--publish-raw', action='store_true')
    ap.add_argument('--raw-calibration-out')
    ap.add_argument('--capture-dir')
    ap.add_argument('--no-raw', action='store_true')
    a = ap.parse_args()
    if not 0 < a.preview_fps <= 20:
        ap.error('--preview-fps must be greater than 0 and at most 20')
    if a.render_fps is not None and not 0 < a.render_fps <= 60:
        ap.error('--render-fps must be greater than 0 and at most 60')
    if a.raw_calibration_out and not a.publish_raw:
        ap.error('--raw-calibration-out requires --publish-raw')
    if a.raw_calibration_out and os.path.lexists(expand(a.raw_calibration_out)):
        ap.error('Raw calibration output already exists. Use a new session name.')
    if a.no_raw and not a.capture_dir:
        ap.error('--no-raw requires --capture-dir')
    if a.demo_ar and (a.pose_only or a.mounted):
        ap.error('--demo-ar requires camera AR and independent camera tracking; omit --pose-only and --mounted')
    if a.patrol_map_frame and (a.demo_ar or a.mounted):
        ap.error('--patrol-map-frame requires the live AR mode without --demo-ar or --mounted')
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    use_rviz = (a.rviz or a.rviz_rgbd) and not a.standalone_window
    if use_rviz:
        from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
        try:
            get_package_share_directory('ar_rviz_overlay')
            get_package_share_directory('rviz_2d_overlay_plugins')
        except PackageNotFoundError as error:
            ap.exit(1, f'[rviz] {error}\n')
    if a.camera_serial is not None:
        cfg['camera']['serial'] = a.camera_serial
    record_path = None
    log_path = os.path.join(expand(cfg['log_dir']), time.strftime('ar_%Y%m%d_%H%M%S.csv'))
    if a.capture_dir:
        capture_dir = os.path.abspath(expand(a.capture_dir))
        if not a.no_raw:
            record_path = os.path.join(capture_dir, 'd435i.db3')
        log_path = os.path.join(capture_dir, 'camera_pose.csv')
        for path in (record_path, log_path):
            if path is not None and os.path.lexists(path):
                ap.error(f'Capture file already exists: {path}')
        os.makedirs(capture_dir, exist_ok=True)

    map_path = expand(cfg.get('preview_map_points')) or os.path.join(os.path.dirname(expand(cfg['occ_points'])), 'map_points.npy')
    patrol = None
    if a.patrol_map_frame:
        from ar_localizer.patrol_feed import PatrolFeed
        try:
            from kitech_patrol_interfaces.msg import PatrolStatus
        except ImportError:
            ap.error('PatrolStatus is not installed. Build kitech_patrol_interfaces in this workspace.')
        try:
            transform = np.eye(4)
            if a.patrol_map_frame == 'unrotated':
                transform_path = os.path.join(os.path.dirname(os.path.abspath(a.config)), 'T_map_xaligned_from_map_corridor.txt')
                transform = np.loadtxt(transform_path)
            patrol = PatrolFeed(transform)
        except (OSError, ValueError) as error:
            ap.error(f'Patrol transform: {error}')
        print(f'[patrol] controller coordinates: {a.patrol_map_frame}, yaw offset {math.degrees(patrol.yaw):+.2f}°', flush=True)
    print(f'[map] {os.path.abspath(map_path)}', flush=True)
    if use_rviz and not os.path.isfile(map_path):
        ap.error(f'Map does not exist: {map_path}')
    from ar_localizer.rs_device import RealSenseBusyError, RealSenseRig
    raw_streams = None
    if a.publish_raw:
        from ar_localizer.raw_ros import RawStreams
        raw_streams = RawStreams()
    try:
        rig = RealSenseRig(cfg['camera'], record_path=record_path, raw_streams=raw_streams)
    except RealSenseBusyError as error:
        ap.exit(1, f'[rs] {error}\n')

    try:
        if a.raw_calibration_out:
            import json
            destination = expand(a.raw_calibration_out)
            calibration = dict(rig.raw_calibration, patrol_map_frame=a.patrol_map_frame, config=os.path.abspath(a.config), map_points=os.path.abspath(map_path), camera_pose_log=os.path.abspath(log_path))
            with open(destination, 'x') as file:
                json.dump(calibration, file, indent=2)
        with rviz_window(use_rviz, map_path, rgbd=a.rviz_rgbd, reference_map=expand(cfg.get('preview_reference_map')), preset=expand(a.rviz_config), patrol=patrol is not None) as rviz:
            run_tracking(a, cfg, rig, log_path, rviz, patrol)
    finally:
        rig.stop()
        print(f'[tracking input] frame queue drops={rig.dropped}; ' f'duplicate or out-of-order stereo frames={rig.non_monotonic_frames}', flush=True)

def run_tracking(a, cfg, rig, log_path, rviz=None, patrol=None):
    from ar_localizer.rs_device import ImuMerger, wait_imu
    from ar_localizer.vio import StereoVIO
    vio = StereoVIO(rig, cfg['vio'])
    merger = ImuMerger()

    worker = None
    if not a.no_reloc:
        from ar_localizer.features import FeatureModels
        from ar_localizer.reloc import Relocalizer, VisualDB
        db = VisualDB(expand(cfg['db_path']))
        if db.meta.get('coordinate_frame', 'map') != 'map':
            raise SystemExit('The visual DB needs a trajectory aligned to the robot map frame.')
        if (db.wh[0], db.wh[1]) != rig.size:
            print('[warn] DB image size %s != camera %s: intrinsics differ, matching will suffer' % (db.wh, rig.size))
        fm = FeatureModels(device=cfg['device'], max_kpts=cfg['reloc']['max_kpts'], retrieval=db.retrieval)
        worker = RelocWorker(Relocalizer(db, fm, cfg['reloc'], camera_height=cfg['align'].get('camera_height_m')))
        worker.start()
        print('[reloc] DB: %d keyframes, device=%s, retrieval=%s' % (len(db), fm.device, db.retrieval))

    extrinsics = se3.load_extrinsics(expand(cfg['extrinsics']))
    robot = extrinsics['robot']
    mounted_check = None
    if a.mounted:
        calibration_serial = cfg['camera'].get('mount_calibration_serial')
        if calibration_serial and rig.serial != calibration_serial:
            print(f'[warn] Mounted calibration was measured with RealSense {calibration_serial}; ' f'verify the mount calibration for {rig.serial}.', flush=True)
        mounted_check = MountedPoseComparison(extrinsics['T_base_lidar'], extrinsics['T_lidar_color'])
    robot = {'length': 0.8, 'width': 0.6, 'height': 0.55, 'center_x': 0.0, **robot}
    occ = None
    demo = None
    if a.demo_ar:
        from ar_localizer.demo_preview import DemoRenderer
        cv2.setNumThreads(2)
        demo = DemoRenderer(rig, cfg, robot)
    elif not a.pose_only:
        occ = OcclusionTester(np.load(expand(cfg['occ_points'])), rig.K_color, rig.size, cfg['occlusion'], cfg['device'])
    render_scale = 1.5 if patrol is not None and occ is not None else 1.0
    render_size = tuple(round(value * render_scale) for value in rig.size)
    screen_occ = ScaledProjection(occ, render_size) if render_scale != 1.0 else occ
    overlay = Overlay(cfg['overlay'], robot, pixel_scale=render_scale)
    aligner = Aligner(cfg['align'])
    camera_height = cfg['align'].get('camera_height_m')
    landmarks = MapLandmarkTracker(rig.K_color)
    rgbd_cloud = None
    if a.rviz_rgbd and rviz is not None:
        from ar_localizer.rgbd_cloud import RgbdCloud
        rgbd_cloud = RgbdCloud(rig.K_depth, rig.K_color, rig.size, rig.depth_scale)
        T_ir1_depth = rig.T_ir1_color @ se3.inv_T(rig.T_depth_color)
    ros = RosLink(cfg['ros'], mounted=a.mounted, rgbd_cloud=rgbd_cloud, camera_view=rviz is not None, patrol=patrol, raw_streams=rig.raw_streams, preview_fps=a.preview_fps)
    ros.start()

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logf = open(log_path, 'x' if a.capture_dir else 'w', newline='', buffering=1)
    log = csv.writer(logf)
    log.writerow(['t_ns', 'vio_ok', 'aligned', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'reloc_ok', 'reloc_inliers', 'reloc_ms', 'align_event', 'map_track_inliers', 'rig_xy_error_m', 'rig_yaw_error_deg', 'rig_lidar_dt_ms', 'rig_camera_x_ahead_of_lidar_m', 'rig_expected_camera_x_ahead_m', 'rig_camera_stamp_ns', 'reloc_extract_ms', 'reloc_match_ms', 'reloc_pnp_ms', 'reloc_method'])

    win = 'AMR AR - SIMULATED ROBOT' if demo is not None else 'AMR AR'
    w, h = render_size
    render_period = 1.0 / a.render_fps if a.render_fps is not None else 0.0
    next_render = 0.0
    wait_image = np.full((h, w, 3), 24, dtype=np.uint8)
    waiting_hud = [('Waiting for RealSense frames', GREY)]
    out = wait_image
    if rviz is None:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280, 720)
        if a.fullscreen:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        overlay.draw(wait_image, None, None, None, None, waiting_hud)
        cv2.imshow(win, wait_image)
    else:
        ros.set_camera_view(wait_image, waiting_hud)

    hist = deque(maxlen=120)
    T_ir1_color = rig.T_ir1_color
    lost_run, debug, paused = 0, False, False
    last_submit, last_submit_color_ns, last_reloc = 0.0, -1, None
    next_cloud, last_depth_stamp = 0.0, -1
    last_image_at = 0.0
    reloc_after_ns = -1
    fps_t, fps_n, fps = time.time(), 0, 0.0
    print('[run] log -> %s' % log_path)

    key_commands = {'q': 'quit', 'm': 'manual', 'd': 'debug', 's': 'screenshot', ' ': 'pause', 'f': 'fullscreen', ('a' if demo is not None else 'r'): 'reset'}

    def poll_command(delay=1):
        if rviz is not None:
            return 'quit' if rviz.poll() is not None else ros.get_camera_command()
        key = cv2.waitKey(delay) & 0xFF
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            return 'quit'
        return key_commands.get(chr(key), chr(key))

    try:
        if demo is not None:
            demo.start()
        while rviz is None or rviz.poll() is None:
            try:
                item = rig.get_frame(timeout=0.08)
            except queue.Empty:
                if time.monotonic() - last_image_at > 0.65:
                    if rviz is None:
                        cv2.imshow(win, wait_image)
                    else:
                        ros.set_camera_view(wait_image, waiting_hud)
                if poll_command() == 'quit':
                    break
                continue
            t_ns = item['t_ns']
            if vio.use_imu:
                wait_imu(rig, merger, t_ns)
                for ti, acc, gyr in merger.pop_before(t_ns):
                    vio.add_imu(ti, acc, gyr)
            T_odom_ir1 = vio.track(t_ns, item['ir1'], item['ir2'])
            vio_ok = T_odom_ir1 is not None
            if vio_ok:
                hist.append((t_ns, T_odom_ir1))
                lost_run = 0
            else:
                lost_run += 1
                if lost_run == cfg['vio']['lost_frames_reinit']:
                    aligner.vio_lost()
                    if worker is not None:
                        worker.cancel()
                    if rgbd_cloud is not None and last_depth_stamp >= 0:
                        ros.clear_rgbd(t_ns)
                        last_depth_stamp = -1
                    hist.clear()
                    landmarks.reset()
                    if mounted_check is not None:
                        mounted_check.reset()
                    reloc_after_ns, last_reloc = t_ns, None
            if paused:
                command = poll_command(30)
                if command == 'quit':
                    break
                if command == 'pause':
                    paused = False
                continue
            if item['color'] is None:
                if poll_command() == 'quit':
                    break
                continue
            t_c, bgr = item['color']

            at_color = color_tracked_pose(hist, t_c)
            T_odom_color = at_color @ T_ir1_color if at_color is not None else None

            if aligner.T is not None and vio_ok:
                T_live = aligner.T @ T_odom_ir1 @ T_ir1_color
                if not camera_height_ok(T_live, camera_height):
                    aligner.start_recovery(f'camera height {T_live[2, 3]:.2f}m outside range', invalidate=True)
                    print(f'[align] {aligner.last_event}', flush=True)
                    if worker is not None:
                        worker.cancel()
                    if rgbd_cloud is not None and last_depth_stamp >= 0:
                        ros.clear_rgbd(t_ns)
                        last_depth_stamp = -1
                    landmarks.reset()
                    if mounted_check is not None:
                        mounted_check.reset()
                    reloc_after_ns, last_reloc, last_submit = t_ns, None, 0.0

            now = time.monotonic()
            reloc_on_turn = False
            if(worker and T_odom_color is not None and t_c > max(last_submit_color_ns, reloc_after_ns) and now - last_submit > cfg['reloc']['period_s']):
                rot_speed = 0.0
                if len(hist) > 3:
                    (ta, Ta), (tb, Tb) = hist[-4], hist[-1]
                    rot_speed = rot_deg(Ta[:3, :3].T @ Tb[:3, :3]) / max(1e-3, (tb - ta) * 1e-9)
                reloc_on_turn = rot_speed >= cfg['reloc']['max_rot_speed_dps']
                if not reloc_on_turn:
                    global_search = aligner.T is None or aligner.recovering
                    prior = None if global_search else aligner.T @ T_odom_color
                    if worker.submit({'bgr': bgr.copy(), 'K': rig.K_color, 'prior': prior, 'T_odom_color': T_odom_color, 't': t_c, 'recovering': global_search}):
                        last_submit = now
                        last_submit_color_ns = t_c
            reloc_ok, reloc_inl, reloc_ms = '', '', ''
            stage_fields = ['', '', '', '']
            track_inliers = 0
            while worker and not worker.results.empty():
                r = worker.results.get()
                job = r['job']
                if job['t'] <= reloc_after_ns:
                    continue
                last_reloc = r
                reloc_ok, reloc_inl, reloc_ms = r['ok'], r.get('inliers', 0), round(r.get('time_ms', 0), 1)
                stage_fields = [round(r[key], 1) if key in r else '' for key in ('extract_ms', 'match_ms', 'pnp_ms')]
                stage_fields.append(r.get('method', ''))
                if r['ok']:
                    was_recovering = aligner.recovering
                    if aligner.update(r['T_map_cam'], job['T_odom_color'], r['inliers'], global_fix=job['recovering'], recovery_quality=r.get('recovery_quality', False)):
                        landmarks.seed(job['t'], job['bgr'], r['inlier_map_points'], r['inlier_pixels'])
                    elif aligner.recovering and not was_recovering:
                        worker.cancel()
                        landmarks.reset()
                        if rgbd_cloud is not None and last_depth_stamp >= 0:
                            ros.clear_rgbd(t_ns)
                            last_depth_stamp = -1
                        last_submit = 0.0
                        print(f'[align] {aligner.last_event}', flush=True)
                if r.get('time_ms', 0.0) >= 1000:
                    print('[reloc] %.0f ms (extract %.0f, match %.0f, PnP %.0f), %s' % (r['time_ms'], r['extract_ms'], r['match_ms'], r['pnp_ms'], aligner.last_event), flush=True)

            if vio_ok and T_odom_color is not None and aligner.T is not None and not aligner.recovering:
                tracked = landmarks.track(t_c, bgr)
                if tracked is not None:
                    T_map_tracked, count = tracked
                    if aligner.refine_from_landmarks(T_map_tracked, T_odom_color):
                        track_inliers = count
                    else:
                        landmarks.reset()

            new_rig_measurement = None
            T_live = (aligner.T @ T_odom_ir1 @ T_ir1_color if aligner.T is not None and vio_ok and not aligner.recovering else None)
            live_valid = T_live is not None and camera_height_ok(T_live, camera_height)
            if live_valid:
                q_camera = se3.rot_to_quat(T_live[:3, :3] @ R_BODY_OPT.T)
                ros.set_camera_pose(T_live[:3, 3], q_camera, stamp_ns=t_ns if a.publish_raw else None)
                if mounted_check is not None:
                    T_visual_base = T_live @ mounted_check.T_color_base
                    ros.set_camera_pose(*se3.T_to_pose_msg_fields(T_visual_base), base=True)
                    mounted_check.add_camera_pose(t_ns, T_live)
                    new_rig_measurement = mounted_check.pair(ros.mounted_robot_pose())

            T_map_color = None
            if live_valid and T_odom_color is not None:
                T_map_color = aligner.T @ T_odom_color
            elif(not aligner.recovering and not vio_ok and last_reloc and last_reloc.get('ok') and abs(t_c - last_reloc['job']['t']) <= 50_000_000):
                T_map_color = last_reloc['T_map_cam']
            if T_map_color is not None and not camera_height_ok(T_map_color, camera_height):
                T_map_color = None

            if rgbd_cloud is not None and now >= next_cloud and live_valid and T_map_color is not None:
                depth_stamp = item['depth_stamp_ns']
                if depth_stamp is not None and depth_stamp > last_depth_stamp and abs(t_c - depth_stamp) < 50_000_000:
                    at_depth = nearest_tracked_pose(hist, depth_stamp)
                    if at_depth is not None:
                        T_map_depth = aligner.T @ at_depth @ T_ir1_depth
                        T_color_depth = se3.inv_T(T_map_color) @ T_map_depth
                        ros.set_rgbd_frame(depth_stamp, item['depth'], bgr, T_map_depth, T_color_depth)
                        next_cloud, last_depth_stamp = now + 0.2, depth_stamp

            fps_n += 1
            if time.time() - fps_t > 1.0:
                fps, fps_n, fps_t = fps_n / (time.time() - fps_t), 0, time.time()
            if now >= next_render:
                next_render = now + render_period
                state, path_xy, age = ros.get(frame_stamp_ns=t_c)
                out = (cv2.resize(bgr, render_size, interpolation=cv2.INTER_CUBIC) if render_scale != 1.0 else bgr.copy())
                if occ is not None and T_map_color is not None:
                    occ.render_map(se3.inv_T(T_map_color))
                    occ.set_live(item['depth'], rig.depth_scale, rig.K_depth, T_ir1_color, T_map_color)
                age_al = aligner.age()
                if worker is None:
                    reloc_status = 'manual mode'
                elif worker.busy:
                    reloc_status = f'running {time.monotonic() - last_submit:.1f}s'
                elif not vio_ok:
                    reloc_status = 'waiting for VIO'
                elif T_odom_color is None:
                    reloc_status = 'waiting for synchronized RGB and IR'
                elif reloc_on_turn:
                    reloc_status = 'waiting for slower turn'
                elif last_reloc is None:
                    reloc_status = '-'
                else:
                    status = 'OK' if last_reloc['ok'] else 'fail'
                    method = last_reloc.get('method', 'matching')
                    reloc_status = '%s %s inl=%d %.0fms' % (status, method, last_reloc.get('inliers', 0), last_reloc.get('time_ms', 0))
                align_label = '-' if age_al is None else f'{age_al:.1f}s ago'
                align_color = GREY if age_al is None else (GREEN if age_al < 3 else YELLOW)
                if aligner.recovering:
                    align_label, align_color = 'RECOVERING', YELLOW
                hud = [('VIO %s' % ('OK' if vio_ok else 'LOST'), GREEN if vio_ok else RED), ('MAP ALIGN ' + align_label, align_color), ('RELOC ' + reloc_status, GREY), ('MAP TRACK %d' % track_inliers, GREEN if track_inliers else GREY), ('%.0f fps  %s' % (fps, aligner.last_event), GREY)]
                if rgbd_cloud is not None and last_depth_stamp >= 0:
                    cloud_age = max(0.0, (t_ns - last_depth_stamp) * 1e-9)
                    hud.append((f'RGB-D {"hold" if cloud_age > 0.4 else "live"} {cloud_age:.1f}s', YELLOW if cloud_age > 0.4 else GREY))
                if demo is None:
                    hud.append(('ROBOT %s' % ('no data' if state is None else 'rx %.0f ms' % (age * 1000)), RED if state is None else GREEN))
                if state is not None and state.get('pose_sync'):
                    sync = state['pose_sync']
                    hud.append(('POSE SYNC ' + sync, YELLOW if sync.startswith(('hold', 'clock')) else GREY))
                if mounted_check is not None:
                    measurement = mounted_check.current(t_ns)
                    if measurement is None:
                        hud.append(('RIG CHECK no recent time-matched poses', GREY))
                    else:
                        sample_age_ms = (t_ns - measurement.camera_stamp_ns) * 1e-6
                        color = GREEN if measurement.xy_error_m < 0.15 and measurement.yaw_error_deg < 5.0 else RED
                        hud.append(('RIG CHECK %.2fm %.1fdeg (age %.0fms)' % (measurement.xy_error_m, measurement.yaw_error_deg, sample_age_ms), color))
                        hud.append(('CAMERA AHEAD %+.2fm (mount %+.2fm)' % (measurement.camera_forward_m, mounted_check.expected_camera_forward_m), color))
                if demo is None:
                    overlay.draw(out, T_map_color, screen_occ, state, path_xy, hud if rviz is None else [])
                else:
                    demo.submit(item, hud if rviz is None else [])
                    latest = demo.latest
                    if latest is not None and time.monotonic() - latest[0] < 0.75:
                        out = latest[1]
                    else:
                        hint = 'See terminal for demo rendering error' if demo.error else 'Preparing simulation overlay'
                        hud.append((hint, GREY))
                        if rviz is None:
                            overlay.draw(out, None, None, None, None, hud)
                if debug and occ is not None and occ.map_depth is not None:
                    dm = np.clip(occ.map_depth, 0, 10) / 10.0
                    dm = cv2.applyColorMap((255 - dm * 255).astype(np.uint8), cv2.COLORMAP_JET)
                    dm = cv2.resize(dm, (out.shape[1] // 3, out.shape[0] // 3), interpolation=cv2.INTER_NEAREST)
                    out[-dm.shape[0]:, -dm.shape[1]:] = dm
                if rviz is None:
                    cv2.imshow(win, out)
                else:
                    ros.set_camera_view(out, hud, stamp_ns=t_c if a.publish_raw else None)
                last_image_at = time.monotonic()

            rig_fields = ['', '', '', '', '', '']
            if new_rig_measurement is not None:
                rig_fields = [*np.round(new_rig_measurement[1:], 3), round(mounted_check.expected_camera_forward_m, 3), new_rig_measurement.camera_stamp_ns]
            if T_map_color is not None:
                q = se3.rot_to_quat(T_map_color[:3, :3])
                log.writerow([t_c, int(vio_ok), int(live_valid), *np.round(T_map_color[:3, 3], 4), *np.round(q, 6), reloc_ok, reloc_inl, reloc_ms, aligner.last_event, track_inliers, *rig_fields, *stage_fields])
            elif reloc_ok != '' or new_rig_measurement is not None or aligner.recovering:
                log.writerow([t_c, int(vio_ok), int(live_valid), *([''] * 7), reloc_ok, reloc_inl, reloc_ms, aligner.last_event, track_inliers, *rig_fields, *stage_fields])

            command = poll_command()
            if command == 'quit':
                break
            if demo is not None:
                reverse, mode = demo.controls
                if command == 'h':
                    demo.controls = not reverse, mode
                elif command == 'r':
                    demo.reset_target.set()
                elif command in ('1', '2', '3'):
                    demo.controls = reverse, int(command) - 1
            if command == 'reset':
                aligner.reset()
                if worker is not None:
                    worker.cancel()
                if rgbd_cloud is not None and last_depth_stamp >= 0:
                    ros.clear_rgbd(t_ns)
                    last_depth_stamp = -1
                landmarks.reset()
                if mounted_check is not None:
                    mounted_check.reset()
                reloc_after_ns, last_reloc = t_c, None
            if command == 'debug':
                debug = not debug
            if command == 'fullscreen':
                full = cv2.getWindowProperty(win, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)
            if command == 'screenshot':
                p = os.path.join(expand(cfg['log_dir']), time.strftime('shot_%H%M%S.png'))
                cv2.imwrite(p, out)
                print('[shot]', p)
            if command == 'pause':
                paused = not paused
            if command == 'manual' and T_odom_color is not None:
                ms = cfg['manual_start']
                R = se3.rpy_to_rot(0, 0, math.radians(ms['yaw_deg'])) @ R_BODY_OPT
                aligner.set_manual(se3.make_T(R, [ms['x'], ms['y'], ms['height']]), T_odom_color)
                if mounted_check is not None:
                    mounted_check.reset()
    finally:
        if demo is not None and demo.ident is not None:
            demo.stop_requested.set()
            demo.join(timeout=1.0)
        ros.stop()
        logf.close()
        if worker is not None:
            worker.stop()
        if rviz is None:
            cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
