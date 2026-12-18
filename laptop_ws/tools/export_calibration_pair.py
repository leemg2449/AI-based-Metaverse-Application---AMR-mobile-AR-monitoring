#!/usr/bin/env python3
import argparse
from pathlib import Path

import cv2

from bag_utils import cloud_xyz, image_to_np, iter_msgs, stamp_sec
from pcio import write_pcd_xyz

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bag', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--at', type=float, default=1.0)
    args = parser.parse_args()
    if args.at < 0:
        parser.error('--at must be non-negative')
    first = None
    image = None
    for _, _, msg in iter_msgs(args.bag, ['/camera/camera/color/image_raw']):
        stamp = stamp_sec(msg)
        if first is None:
            first = stamp
        if stamp >= first + args.at:
            image = msg
            break
    if image is None:
        parser.error('No colour image at requested offset')
    image_stamp = stamp_sec(image)
    scan = None
    for _, _, msg in iter_msgs(args.bag, ['/ouster/points']):
        stamp = stamp_sec(msg)
        if abs(stamp - image_stamp) <= 0.1 and (scan is None or abs(stamp - image_stamp) < abs(stamp_sec(scan) - image_stamp)):
            scan = msg
        if stamp > image_stamp + 0.1:
            break
    if scan is None:
        parser.error('No Ouster scan within 100 ms of the selected image')
    if scan.header.frame_id != 'os_sensor':
        parser.error(f'Expected /ouster/points in os_sensor, got {scan.header.frame_id}')
    points = cloud_xyz(scan)
    if not len(points):
        parser.error('Selected Ouster scan has no finite points')
    args.out.mkdir(parents=True)
    write_pcd_xyz(args.out / 'scan.pcd', points)
    if not cv2.imwrite(str(args.out / 'color.png'), image_to_np(image)):
        raise OSError('Cannot write colour image')
    print(f'Packed {len(points)} os_sensor points; image/scan delta {(stamp_sec(scan) - image_stamp)*1000:.1f} ms')

if __name__ == '__main__':
    main()
