#!/usr/bin/env python3
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from matplotlib.path import Path as PolygonPath
import numpy as np
import yaml

from pcio import write_pcd_xyz

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_MAP = WORKSPACE / 'data/extensions/mapping_01_final_add_03_xaligned'

def polygons_from_regions(regions):
    if not isinstance(regions, list) or not regions:
        raise ValueError('Draw at least one polygon.')
    polygons = []
    for region in regions:
        xy = np.asarray(region, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all():
            raise ValueError('Each polygon needs at least three finite XY vertices.')
        if np.array_equal(xy[0], xy[-1]):
            xy = xy[:-1]
        area2 = np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1))
        if abs(area2) < 1e-8:
            raise ValueError('The polygon needs a nonzero area. Trace its outline without crossings.')
        if area2 < 0:
            xy = xy[::-1]
        polygons.append((PolygonPath(xy), xy.min(axis=0), xy.max(axis=0)))
    return polygons

def keep_mask(points, polygons, mode):
    xy = points[:, :2]
    inside = np.zeros(len(points), dtype=bool)
    margin = 1e-8
    for polygon, low, high in polygons:
        candidate = (~inside & (xy[:, 0] >= low[0] - margin) & (xy[:, 0] <= high[0] + margin) & (xy[:, 1] >= low[1] - margin) & (xy[:, 1] <= high[1] + margin))
        inside[candidate] = polygon.contains_points(xy[candidate], radius=margin)
    return inside if mode == 'keep' else ~inside

def crop_database(source, destination, polygons, mode, min_features):
    meta = json.loads((source / 'meta.json').read_text())
    features = destination / 'feats'
    features.mkdir(parents=True)
    for name in ('images', 'depth'):
        if (source / name).is_dir():
            (destination / name).mkdir()
    keyframes = meta['keyframes']
    centers = np.array([np.asarray(frame['T_map_color'])[:3, 3] for frame in keyframes])
    selected = np.flatnonzero(keep_mask(centers, polygons, mode))
    kept = []
    for i in selected:
        frame = keyframes[i]
        name = frame['name']
        with np.load(source / 'feats' / f'{name}.npz') as stored:
            arrays = dict(stored)
        points = arrays['pts3d']
        valid = np.isfinite(points).all(axis=1)
        keep = keep_mask(points[valid], polygons, mode)
        count = int(keep.sum())
        if count < min_features:
            continue
        points[np.flatnonzero(valid)[~keep]] = np.nan
        frame['n_3d'] = count
        np.savez_compressed(features / f'{name}.npz', **arrays)
        for subdir, ext in (('images', 'jpg'), ('depth', 'png')):
            image = Path(subdir) / f'{name}.{ext}'
            if (source / image).is_file():
                shutil.copy2(source / image, destination / image)
        kept.append(i)
    if not kept:
        raise ValueError('This crop would remove all usable camera keyframes.')
    descriptors = np.load(source / 'global_desc.npy')
    if len(descriptors) != len(keyframes):
        raise ValueError('Visual descriptor rows do not match the keyframe metadata.')
    np.save(destination / 'global_desc.npy', descriptors[kept])
    meta['keyframes'] = [keyframes[i] for i in kept]
    return meta

def crop_map(source, output, regions, mode):
    source, output = source.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError('Choose a new output directory outside the input map.')
    polygons = polygons_from_regions(regions)
    config = yaml.safe_load((source / 'config.yaml').read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.map_crop_', dir=output.parent) as temporary:
        stage = Path(temporary) / 'map_export'
        map_in, map_out = source / 'map', stage / 'map'
        map_out.mkdir(parents=True)
        counts = {}
        for name in ('map_points.npy', 'map_occ_points.npy'):
            old = np.load(map_in / name, mmap_mode='r')
            points = old[keep_mask(old, polygons, mode)]
            np.save(map_out / name, points)
            counts[name] = {'before': len(old), 'after': len(points)}
            if name == 'map_points.npy':
                if not len(points):
                    raise ValueError('This crop would remove the entire LiDAR map.')
                write_pcd_xyz(map_out / 'map.pcd', points)
                with (map_out / 'map.ply').open('wb') as ply:
                    ply.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n' 'property float x\nproperty float y\nproperty float z\nend_header\n').encode('ascii'))
                    ply.write(points.astype('<f4', copy=False).tobytes())

        shutil.copy2(map_in / 'extrinsics.yaml', map_out / 'extrinsics.yaml')
        for path in map_in.rglob('*.tum'):
            rows = np.loadtxt(path, dtype=str, ndmin=2)
            rows = rows[keep_mask(rows[:, 1:3].astype(float), polygons, mode)]
            if len(rows) >= 2:
                target = map_out / path.relative_to(map_in)
                target.parent.mkdir(parents=True, exist_ok=True)
                np.savetxt(target, rows, fmt='%s')

        meta = crop_database(source / 'vdb', stage / 'vdb', polygons, mode, max(4, int(config['reloc']['min_inliers'])))
        if (map_out / 'traj_lidar_map.tum').exists():
            meta['traj'] = str(output / 'map/traj_lidar_map.tum')
        else:
            meta.pop('traj', None)
        (stage / 'vdb/meta.json').write_text(json.dumps(meta))
        for key, relative in (('db_path', 'vdb'), ('occ_points', 'map/map_occ_points.npy'), ('extrinsics', 'map/extrinsics.yaml')):
            config[key] = str(output / relative)
        for obsolete in ('preview_reference_map', 'preview_map_points'):
            config.pop(obsolete, None)
        (stage / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        for transform in source.glob('T_map_*.txt'):
            shutil.copy2(transform, stage / transform.name)
        start = config.get('manual_start')
        start_inside = start is not None and bool(keep_mask(np.array([[start['x'], start['y']]]), polygons, mode)[0])
        report = {'source': str(source), 'mode': mode, 'polygons': regions, 'counts': counts, 'keyframes_after': len(meta['keyframes']), 'manual_start_passes_crop': start_inside}
        (stage / 'crop_regions.json').write_text(json.dumps(report, indent=2))
        stage.rename(output)
    return report

def edit_map(source, output, mode):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.widgets import Button, PolygonSelector

    cloud = np.load(source / 'map/map_points.npy', mmap_mode='r')
    walls = cloud[(cloud[:, 2] > 0.25) & (cloud[:, 2] < 2.0), :2]
    if len(walls) == 0:
        walls = cloud[:, :2]
    display = walls[::max(1, len(walls) // 160_000)]
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.subplots_adjust(bottom=.15)
    title = 'Remove inside polygons' if mode == 'remove' else 'Keep inside polygons'
    fig.suptitle(title + ' | click vertices and click the first vertex to close')
    ax.set(xlabel='Map X (m)', ylabel='Map Y (m)', aspect='equal')
    ax.grid(alpha=.25)
    scatter = ax.scatter(*display.T, s=1, c='#456674', linewidths=0, alpha=.55)
    note = fig.text(.13, .085, 'Use the toolbar to pan and zoom. Esc cancels the polygon in progress.')
    regions, patches = [], []
    colors = np.array([to_rgba('#456674'), to_rgba('#ca4939')])
    executor = ThreadPoolExecutor(max_workers=1)
    job = None

    def refresh():
        if regions:
            inside = keep_mask(display, polygons_from_regions(regions), 'keep')
            drop = inside if mode == 'remove' else ~inside
            scatter.set_color(colors[drop.astype(np.uint8)])
        else:
            scatter.set_color('#456674')
        fig.canvas.draw_idle()

    def add(vertices):
        region = np.asarray(vertices).tolist()
        try:
            polygons_from_regions([region])
        except ValueError as error:
            note.set_text(str(error))
        else:
            regions.append(region)
            patches.append(ax.fill(*np.asarray(region).T, color='#edac4a', alpha=.21)[0])
            note.set_text(f'{len(regions)} polygon(s). Draw another, undo, or save the crop.')
            refresh()
        timer.start()

    selector = PolygonSelector(ax, add, useblit=True)
    timer = fig.canvas.new_timer(interval=10)
    timer.single_shot = True
    timer.add_callback(selector.clear)

    def undo(_event):
        selector.clear()
        if regions:
            regions.pop()
            patches.pop().remove()
            note.set_text(f'{len(regions)} polygon(s).')
            refresh()

    def check_save():
        if not job.done():
            return
        save_timer.stop()
        try:
            report = job.result()
        except (ValueError, OSError) as error:
            note.set_text(str(error))
            save_button.set_active(True)
            selector.set_active(True)
            undo_button.set_active(True)
        else:
            _, text = result_lines(output, report)
            note.set_text(text)
            print_report(output, report)
        fig.canvas.draw_idle()

    save_timer = fig.canvas.new_timer(interval=180)
    save_timer.add_callback(check_save)

    def save(_event):
        nonlocal job
        if not regions:
            note.set_text('Draw at least one polygon before saving.')
            fig.canvas.draw_idle()
            return
        note.set_text('Saving the LiDAR map and camera database...')
        selector.set_active(False)
        save_button.set_active(False)
        undo_button.set_active(False)
        job = executor.submit(crop_map, source, output, list(regions), mode)
        save_timer.start()
        fig.canvas.draw_idle()

    undo_button = Button(fig.add_axes([.70, .032, .09, .05]), 'Undo')
    undo_button.on_clicked(undo)
    save_button = Button(fig.add_axes([.81, .032, .10, .05]), 'Save map')
    save_button.on_clicked(save)
    try:
        plt.show()
    finally:
        executor.shutdown()

def result_lines(output, report):
    map_points = report['counts']['map_points.npy']
    return (f'LiDAR points {map_points["before"]:,} -> {map_points["after"]:,} | ' f'camera keyframes {report["keyframes_after"]}', f'Saved {output.name}' + ('' if report['manual_start_passes_crop'] else ' | manual start is outside the retained area'))

def print_report(output, report):
    print(*result_lines(output, report), sep='\n')
    print(f'Config: {output.resolve() / "config.yaml"}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--map', type=Path, default=DEFAULT_MAP)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=('remove', 'keep'))
    parser.add_argument('--regions', type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.map.resolve()):
        parser.error('Choose a new output directory outside the input map.')
    try:
        if args.regions:
            cut = json.loads(args.regions.read_text())
            report = crop_map(args.map, args.out, cut['polygons'], args.mode or cut['mode'])
            print_report(args.out, report)
        else:
            edit_map(args.map, args.out, args.mode or 'remove')
    except (ValueError, OSError) as error:
        parser.error(str(error))

if __name__ == '__main__':
    main()
