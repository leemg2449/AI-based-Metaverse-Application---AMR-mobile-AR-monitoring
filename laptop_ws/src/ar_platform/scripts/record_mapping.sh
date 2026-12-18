#!/usr/bin/env bash
set -eo pipefail
workspace=$(cd "$(dirname "$(realpath "$0")")/../../.." && pwd)
name=${1:-mapping_$(date +%Y%m%d_%H%M%S)}
mode=${2:-rgbd}
[[ "$name" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "사용할 수 없는 bag 이름입니다."; exit 2; }
topics=(/mapping/points /ouster/imu /tf_static)
case "$mode" in
  rgbd) topics+=(/camera/camera/color/image_raw /camera/camera/color/camera_info
                 /camera/camera/aligned_depth_to_color/image_raw) ;;
  lidar) ;;
  *) echo "사용법: $0 [bag 이름] [rgbd|lidar]"; exit 2 ;;
esac
out="$workspace/data/bags/$name"
test ! -e "$out" || { echo "기존 bag이 있습니다. $out"; exit 1; }
for topic in "${topics[@]}"; do
  args=(--field header.stamp)
  if [[ "$topic" == /tf_static ]]; then
    args=(--qos-durability transient_local --qos-reliability reliable)
  fi
  if ! timeout 8 ros2 topic echo "$topic" --no-daemon --spin-time 1.5 --once "${args[@]}" >/dev/null; then
    echo "메시지를 수신하지 못했습니다. $topic"
    exit 1
  fi
done
echo "저장 경로 $out"
echo "Subscribed to topic 로그가 모두 나온 후 5초간 정지하세요. 주행을 마치면 Ctrl+C로 종료하세요."
exec ros2 bag record -s mcap --qos-profile-overrides-path "$workspace/src/ar_platform/config/record_qos.yaml" -o "$out" "${topics[@]}"
