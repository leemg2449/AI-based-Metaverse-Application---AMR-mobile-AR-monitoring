#!/usr/bin/env python3
import argparse
from collections import defaultdict
from pathlib import Path
from struct import unpack_from

from rosbags.rosbag2 import Reader

RAW_LIDAR = '/ouster/points'
CROPPED_LIDAR = '/mapping/points'
IMU = '/ouster/imu'
STATIC_TF = '/tf_static'
COLOR = '/camera/camera/color/image_raw'
DEPTH = '/camera/camera/aligned_depth_to_color/image_raw'
COLOR_INFO = '/camera/camera/color/camera_info'

def header_ns(raw):
    if len(raw) < 12 or raw[0] != 0 or raw[1] not in (0, 1):
        raise ValueError('Expected a CDR sensor Header')
    seconds, nanoseconds = unpack_from('<iI' if raw[1] else '>iI', raw, 4)
    if nanoseconds >= 1_000_000_000:
        raise ValueError('Invalid sensor header timestamp')
    return seconds * 1_000_000_000 + nanoseconds

def check(path, rgbd=True, lidar_hz=10.0, camera_hz=15.0):
    with Reader(path) as reader:
        available = {conn.topic for conn in reader.connections}
        lidar = RAW_LIDAR if RAW_LIDAR in available else CROPPED_LIDAR
        limits = {lidar: (lidar_hz, 1.75 / lidar_hz, .99), IMU: (100, .10, .98)}
        if rgbd:
            limits.update({topic: (camera_hz, 3.0 / camera_hz, .97) for topic in (COLOR, DEPTH, COLOR_INFO)})
        expected = {*limits, STATIC_TF}
        missing = expected - available
        if missing:
            raise ValueError(f'필수 토픽이 없습니다. {", ".join(sorted(missing))}')
        counts = defaultdict(int)
        tf_count = 0
        times = defaultdict(list)
        start = reader.start_time
        selected = [conn for conn in reader.connections if conn.topic in expected]
        for conn, receive_ns, raw in reader.messages(connections=selected):
            counts[conn.id] += 1
            if conn.topic == STATIC_TF:
                tf_count += 1
            else:
                times[conn.topic].append((header_ns(raw), receive_ns))
        for conn in selected:
            if counts[conn.id] != conn.msgcount:
                raise ValueError(f'읽은 개수와 metadata가 다릅니다. {conn.topic}')

    passed = tf_count > 0
    ingress_file = Path(path) / 'recorder_ingress.tsv'
    if ingress_file.exists():
        ingress = {topic: int(count) for topic, count in (line.split('\t') for line in ingress_file.read_text().splitlines())}
        file_counts = {topic: len(times[topic]) for topic in limits}
        file_counts[STATIC_TF] = tf_count
        for topic, count in file_counts.items():
            if ingress.get(topic) != count:
                passed = False
                print(f'[FAIL] 기록기 수신과 저장 개수 불일치 {topic}, 수신 {ingress.get(topic)} / 저장 {count}')
    oldest = min((t[0][1] for t in times.values() if t), default=start)
    latest = max((t[-1][1] for t in times.values() if t), default=start)
    for topic, (nominal, gap_limit, fraction) in limits.items():
        t = times[topic]
        if len(t) < 2:
            print(f'[FAIL] {topic}, {len(t)} messages')
            passed = False
            continue
        header_steps = [(b[0] - a[0]) * 1e-9 for a, b in zip(t, t[1:])]
        arrival_steps = [(b[1] - a[1]) * 1e-9 for a, b in zip(t, t[1:])]
        span = (t[-1][0] - t[0][0]) * 1e-9
        hz = (len(t) - 1) / span if span > 0 else 0.0
        reversed_count = sum(gap <= 0 for gap in header_steps)
        header_max, arrival_max = max(header_steps), max(arrival_steps)
        late_start = (t[0][1] - oldest) * 1e-9
        early_end = (latest - t[-1][1]) * 1e-9
        healthy = (hz >= nominal * fraction and not reversed_count and header_max <= gap_limit and max(late_start, early_end) <= .5)
        print(f'[{"OK" if healthy else "FAIL"}] {topic}, {len(t)} msgs, {hz:.2f} Hz, ' f'최대 공백 header={header_max:.3f}s / 수신={arrival_max:.3f}s, 역행/중복={reversed_count}')
        if arrival_max > max(gap_limit, .15) and header_max <= gap_limit:
            print(f'  [WARN] 수신 지연 {arrival_max:.3f}s. 센서 타임스탬프는 연속적입니다.')
        if max(late_start, early_end) > .5:
            print(f'  시작 지연 {late_start:.3f}s, 조기 종료 {early_end:.3f}s')
        if not healthy:
            gaps = sorted(enumerate(arrival_steps), key=lambda row: max(row[1], header_steps[row[0]]), reverse=True)
            for i, gap in gaps[:3]:
                print(f'  녹화 {(t[i][1] - start)*1e-9:.2f}~{(t[i+1][1] - start)*1e-9:.2f}s ' f'header {header_steps[i]:.3f}s / 수신 {gap:.3f}s')
        passed &= healthy
    print('[PASS] 기록 주기 검사 통과' if passed else '[FAIL] 본주행 또는 맵 생성 전에 끊긴 토픽을 확인하세요.')
    return passed

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('bag', type=Path)
    parser.add_argument('--lidar-only', action='store_true')
    parser.add_argument('--lidar-hz', type=float, default=10.0)
    parser.add_argument('--camera-hz', type=float, default=15.0)
    args = parser.parse_args()
    if args.lidar_hz <= 0 or args.camera_hz <= 0:
        parser.error('Hz must be positive')
    try:
        return 0 if check(args.bag, not args.lidar_only, args.lidar_hz, args.camera_hz) else 1
    except Exception as error:
        parser.exit(2, f'{error}\n')

if __name__ == '__main__':
    raise SystemExit(main())
