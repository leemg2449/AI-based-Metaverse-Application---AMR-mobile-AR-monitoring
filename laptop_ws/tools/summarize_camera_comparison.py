#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ar_localizer'))
from ar_localizer import se3

AXES = ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')
MODES = ('project', 'vio', 'slam')
LABELS = {'project': 'Project + RGB map DB', 'vio': 'PyCuVSLAM Stereo VIO', 'slam': 'PyCuVSLAM online SLAM'}
COLORS = {'project': '#007f73', 'vio': '#ce5d26', 'slam': '#3773b7'}

def read_csv(path):
    with path.open() as stream:
        return {int(row['t_ns']): row for row in csv.DictReader(stream)}

def poses(rows, stamps, mode):
    result = []
    for stamp in stamps:
        row = rows.get(stamp, {})
        fields = [row.get(f'{mode}_{axis}') for axis in AXES]
        pose = None
        if all(fields):
            v = np.asarray(fields, dtype=float)
            if np.isfinite(v).all() and np.linalg.norm(v[3:]) > 1e-6:
                pose = se3.make_T(se3.quat_to_rot(v[3:]), v[:3])
        result.append(pose)
    return result

def first_stable(t, good, after, duration=.5):
    start = None
    for i, now in enumerate(t):
        if now < after or not good[i]:
            start = None
            continue
        if start is None or (i and now - t[i - 1] > .15):
            start = now
        if now - start >= duration:
            return float(start - after)
    return None

def common_metrics(trajectory, reference):
    distance = np.full(len(trajectory), np.nan)
    angle = distance.copy()
    for i, (a, b) in enumerate(zip(trajectory, reference)):
        if a is not None and b is not None:
            distance[i] = np.linalg.norm(a[:3, 3] - b[:3, 3])
            angle[i] = np.rad2deg(Rotation.from_matrix(b[:3, :3].T @ a[:3, :3]).magnitude())
    return distance, angle

def positions(trajectory):
    return np.array([T[:3, 3] if T is not None else [np.nan] * 3 for T in trajectory])

def lidar_reference(path, stamps):
    rows = read_csv(path)
    available = sorted(rows)
    if not available:
        raise ValueError('LiDAR camera reference CSV is empty')
    indices = np.searchsorted(available, stamps)
    result = []
    for stamp, index in zip(stamps, indices):
        candidates = available[max(0, index - 1):index + 1]
        nearest = min(candidates, key=lambda t: abs(t - stamp))
        if abs(nearest - stamp) > 75_000_000:
            result.append(None)
            continue
        value = np.array([float(rows[nearest][axis]) for axis in AXES])
        result.append(se3.make_T(se3.quat_to_rot(value[3:]), value[:3]))
    return result

def export_per_second(out, secs, have, error, reference, external_reference):
    buckets = secs.astype(int)
    reference_available = np.asarray([pose is not None for pose in reference])
    with (out / 'per_second.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['start_s', 'method', 'stereo_frames', 'poses', 'reference_frames', 'paired_poses', 'poses_within_0.25m_5deg', 'at_least_one_pose', 'at_least_one_agreement'])
        for second in range(buckets[-1] + 1):
            frame = buckets == second
            for mode in MODES:
                d, a = error[mode]
                count = np.count_nonzero(frame & have[mode])
                agreement = np.count_nonzero(frame & (d <= .25) & (a <= 5))
                paired = np.count_nonzero(frame & np.isfinite(d))
                n_ref = np.count_nonzero(frame & reference_available)
                evaluable = n_ref > 0 and (external_reference or mode != 'project')
                writer.writerow([second, mode, frame.sum(), count, n_ref, paired, agreement if evaluable else '', int(count > 0), int(agreement > 0) if evaluable else ''])

def export_trajectory(out, secs, mode, trajectory, reference, reference_label):
    fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
    xyz = positions(trajectory)
    if reference is not None:
        ref = positions(reference)
        ax.plot(ref[:, 0], ref[:, 1], color='0.65', linestyle='--', label=reference_label)
        ax.legend(loc='best')
    ax.plot(xyz[:, 0], xyz[:, 1], color=COLORS[mode], linewidth=.8, alpha=.5)
    valid = np.isfinite(xyz[:, :2]).all(axis=1)
    if valid.any():
        trace = ax.scatter(xyz[valid, 0], xyz[valid, 1], c=secs[valid], s=5, cmap='viridis')
        fig.colorbar(trace, ax=ax, label='Time (s)')
    else:
        ax.text(.5, .5, 'No map-aligned poses', transform=ax.transAxes, ha='center')
    ax.set(title=LABELS[mode], xlabel='map X (m)', ylabel='map Y (m)', aspect='equal')
    ax.grid(alpha=.22)
    fig.savefig(out / f'trajectory_{mode}.png', dpi=160)
    plt.close(fig)

def report_shake_events(path, secs, have, error, map_fix, output):
    with path.open() as f:
        events = sorted(csv.DictReader(f), key=lambda row: float(row['start_s']))
    if not events or any(not 0 <= float(e['start_s']) < float(e['end_s']) < secs[-1] for e in events):
        raise ValueError('Shake events must be within the replay interval')
    with (output/'shake_recovery.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['event', 'start_s', 'end_s', 'peak_deg_s', 'method', 'poses_in_event', 'frames_in_event', 'stable_pose_delay_s', 'accepted_project_map_fix_delay_s', 'project_agreement_delay_s'])
        for i, event in enumerate(events):
            start, end = float(event['start_s']), float(event['end_s'])
            following = float(events[i+1]['start_s']) if i+1 < len(events) else secs[-1]
            until = min(end + 6., following)
            during = (secs >= start) & (secs <= end)
            post = (secs >= end) & (secs < until)
            fixes = secs[map_fix & post]
            for mode in MODES:
                d, a = error[mode]
                resumed = first_stable(secs[post], have[mode][post], end)
                agreed = first_stable(secs[post], ((d <= .25) & (a <= 5))[post], end) if mode != 'project' else None
                fixed = fixes[0] - end if mode == 'project' and len(fixes) else None
                writer.writerow([event['event'], start, end, event['peak_deg_s'], mode, np.count_nonzero(have[mode] & during), np.count_nonzero(during), resumed, fixed, agreed])
    return events

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--native', type=Path, required=True)
    ap.add_argument('--project', type=Path, required=True)
    ap.add_argument('--reference', type=Path)
    ap.add_argument('--lidar-reference', type=Path)
    ap.add_argument('--blackout', type=float, nargs=2, metavar=('START', 'END'))
    ap.add_argument('--events', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    native, project = read_csv(args.native), read_csv(args.project)
    if not native or native.keys() != project.keys():
        ap.error('Native and project must contain the same stereo timestamps')
    if args.blackout and args.reference is None:
        if args.lidar_reference is None:
            ap.error('A blackout comparison requires --reference or --lidar-reference')
    if args.reference and args.lidar_reference:
        ap.error('Select one reference')
    reference_rows = read_csv(args.reference) if args.reference else project
    stamps = sorted(native)
    if reference_rows.keys() != native.keys():
        ap.error('Reference must use exactly the same stereo timestamps')
    secs = (np.asarray(stamps, dtype=np.int64) - stamps[0]) / 1e9
    reference = lidar_reference(args.lidar_reference, stamps) if args.lidar_reference else poses(reference_rows, stamps, 'project')
    reference_label = 'LiDAR-derived camera pose' if args.lidar_reference else 'Project map pose'
    external_reference = bool(args.lidar_reference or args.reference)
    trajectories = {mode: poses(project if mode == 'project' else native, stamps, mode) for mode in MODES}
    have = {mode: np.asarray([T is not None for T in track]) for mode, track in trajectories.items()}
    window = secs < args.blackout[0] if args.blackout else secs <= 20
    anchors = {}
    for mode in ('vio', 'slam'):
        track = trajectories[mode]
        i = next((i for i in range(len(stamps)) if window[i] and reference[i] is not None and track[i] is not None), None)
        if i is None:
            trajectories[mode] = [None] * len(stamps)
            continue
        anchors[mode] = float(secs[i])
        T_map_native = reference[i] @ se3.inv_T(track[i])
        trajectories[mode] = [T_map_native @ T if j >= i and T is not None else None for j, T in enumerate(track)]

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out/'comparison_metrics.csv'
    error = {mode: common_metrics(track, reference) for mode, track in trajectories.items()}
    export_per_second(args.out, secs, have, error, reference, external_reference)
    with (args.out / 'map_trajectories.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['t_ns', *[f'{mode}_{axis}' for mode in MODES for axis in ('x', 'y')]])
        xy = [positions(trajectories[mode])[:, :2] for mode in MODES]
        for stamp, *points in zip(stamps, *xy):
            writer.writerow([stamp, *[coord for point in points for coord in point]])
    with path.open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['t_ns', 'elapsed_s', *[f'{mode}_{k}' for mode in MODES for k in ('has_pose', 'delta_m', 'delta_deg')]])
        for i, t in enumerate(stamps):
            writer.writerow([t, secs[i], *[v for mode in MODES for v in (int(have[mode][i]), error[mode][0][i], error[mode][1][i])]])
    lines = [('LiDAR-derived camera poses use the recorded base pose and fixed mounting calibration. ' 'Nearest reference within 75 ms. No surveyed ground truth.' if args.lidar_reference else 'Project map trajectory is a comparison reference, not physical ground truth.'), 'Each native trajectory is rigidly aligned once before the blackout or within the first 20 s.', 'Project replay runs RGB relocalization synchronously; no live CPU or GPU throughput is measured.', 'Recovery requires a continuous 0.5 s interval; None means no qualifying interval was observed.']
    same_vio = all(all(native[t].get(f'vio_{axis}') == project[t].get(f'vio_{axis}') for axis in AXES) for t in stamps)
    lines.append(f'Identical VIO pose stream in native and project CSVs: {same_vio}.')
    if not same_vio:
        lines.append('Different VIO outputs confound isolation of the map relocalization effect.')
    if args.blackout and args.reference:
        before = secs < args.blackout[0]
        d_pre, _ = common_metrics(poses(project, stamps, 'vio'), poses(reference_rows, stamps, 'vio'))
        prefix = d_pre[before & np.isfinite(d_pre)]
        if len(prefix):
            levels = np.percentile(prefix, [50, 95, 100])
            lines.append(f'Pre-blackout raw VIO difference across runs p50/p95/max: ' f'{levels[0]:.3f}/{levels[1]:.3f}/{levels[2]:.3f} m.')
            if levels[2] > .05:
                lines.append('Pre-blackout poses already differ; a blackout-only causal claim is unsupported.')
    for mode in MODES:
        d, a = error[mode]
        mask = np.isfinite(d) & ((secs >= anchors[mode]) if mode in anchors else True)
        coverage = np.count_nonzero(have[mode]) / len(stamps)
        lines.append(f'{LABELS[mode]}: pose output {coverage:.1%}, anchor {anchors.get(mode, "map / unavailable")}')
        if mask.any() and (mode != 'project' or external_reference):
            lines.append(f'  Difference to {reference_label} p50/p95: ' f'{np.median(d[mask]):.3f}/{np.percentile(d[mask],95):.3f} m, ' f'{np.median(a[mask]):.2f}/{np.percentile(a[mask],95):.2f} deg')
        if args.blackout:
            start, end = args.blackout
            during = (secs >= start) & (secs < end)
            resumed = first_stable(secs, have[mode], end)
            agreed = first_stable(secs, (d <= .25) & (a <= 5), end)
            lines.extend([f'  Pose samples during blackout: {np.count_nonzero(have[mode] & during)}/{during.sum()}', f'  First stable pose output after blackout (s): {resumed}', f'  First stable agreement within 0.25 m and 5 deg (s): {agreed}'])
    events = []
    if args.events:
        fixes = np.asarray([project[t].get('map_fix') == '1' for t in stamps])
        events = report_shake_events(args.events, secs, have, error, fixes, args.out)
        lines.append(f'shake_recovery.csv: {len(events)} high-rotation intervals; follow-up capped at 6 s or the next event.')
    (args.out/'summary.txt').write_text('\n'.join(lines) + '\n')
    fig, axes = plt.subplot_mosaic([['path', 'difference'], ['path', 'availability']], figsize=(12, 5), layout='constrained')
    xy_ax, time_ax, avail_ax = (axes[key] for key in ('path', 'difference', 'availability'))
    if external_reference:
        xyz = positions(reference)
        xy_ax.plot(xyz[:, 0], xyz[:, 1], '--', color='0.55', linewidth=1, label=reference_label)
    time_ax.set_title(f'Difference to {reference_label}')
    for row, mode in enumerate(MODES):
        if mode == 'project' and not external_reference:
            plot_dist = False
        else:
            plot_dist = True
        xyz = positions(trajectories[mode])
        xy_ax.plot(xyz[:, 0], xyz[:, 1], color=COLORS[mode], label=LABELS[mode], linewidth=1)
        if plot_dist:
            time_ax.plot(secs, error[mode][0], color=COLORS[mode], linewidth=1)
        ok = have[mode]
        avail_ax.scatter(secs[ok], np.full(ok.sum(), row), s=4, color=COLORS[mode], marker='|')
        export_trajectory(args.out, secs, mode, trajectories[mode], reference if external_reference else None, reference_label)
    if args.blackout:
        time_ax.axvspan(*args.blackout, color='0.88', zorder=0)
        avail_ax.axvspan(*args.blackout, color='0.88', zorder=0)
    for event in events:
        start, end = float(event['start_s']), float(event['end_s'])
        time_ax.axvspan(start, end, color='#f3dcab', zorder=0)
        avail_ax.axvspan(start, end, color='#f3dcab', zorder=0)
    xy_ax.set(title='Camera trajectories', xlabel='map X (m)', ylabel='map Y (m)', aspect='equal')
    xy_ax.legend(fontsize=8)
    time_ax.set(ylabel='Position difference (m)', xlim=(secs[0], secs[-1] + .01))
    avail_ax.set(xlabel='Time from first stereo pair (s)', title='Pose output availability', xlim=time_ax.get_xlim(), ylim=(-.5, len(MODES) - .5))
    avail_ax.set_yticks(range(len(MODES)), ['Project', 'VIO', 'Native SLAM'])
    for ax in (xy_ax, time_ax, avail_ax):
        ax.grid(alpha=.22)
    fig.savefig(args.out/'comparison.png', dpi=180)
    plt.close(fig)
    print('\n'.join(lines))

if __name__ == '__main__':
    main()
