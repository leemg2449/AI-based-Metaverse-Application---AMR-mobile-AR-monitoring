#!/usr/bin/env bash
set -eo pipefail
workspace=$(cd "$(dirname "$0")/.." && pwd)
if (( $# < 1 || $# > 4 )); then
  echo "사용법: $0 <bag 디렉터리> [cpu|gpu] [출력 이름] [보정 YAML]"
  exit 2
fi
bag=$(realpath -e -- "$1")
mode=${2:-cpu}
source "$workspace/scripts/env.sh" "$mode"
export OPENBLAS_NUM_THREADS=1
name=${3:-$(basename "$bag")}
calibration=$(realpath -e -- "${4:-$workspace/src/ar_platform/config/extrinsics.yaml}")
[[ "$name" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "출력 이름은 영문, 숫자, - 및 _로 지정하세요."; exit 2; }
root="$workspace/data/glim_dump/$name"
map="$workspace/data/map/$name"
if [[ -e "$map" || -e "$root" ]]; then
  echo "같은 이름의 결과가 있습니다. 입력 bag 이름을 확인하세요. $name"
  exit 1
fi
python="$workspace/.venv/bin/python"
lidar_topic=$(PYTHONPATH="$workspace/tools${PYTHONPATH:+:$PYTHONPATH}" "$python" - "$bag" <<'PY'
from bag_utils import list_topics
from pathlib import Path
import sys

topics = list_topics(Path(sys.argv[1]))
for name in ('/mapping/points', '/ouster/points'):
    if name in topics and topics[name][1]:
        print(name)
        break
else:
    raise SystemExit('LiDAR point cloud topic is missing or empty')
PY
)
if [[ "$lidar_topic" == /ouster/points ]]; then
  "$python" "$workspace/tools/check_mapping_bag.py" "$bag" --lidar-only
  processed=$(mktemp -d "$(dirname "$bag")/.amr-lidar-XXXXXX")
  trap 'rm -rf -- "$processed"' EXIT
  "$python" "$workspace/tools/prepare_lidar_mapping_bag.py" "$bag" "$processed/lidar" --padding-m "${AMR_CROP_PADDING_M:-0.15}"
  bag="$processed/lidar"
fi
mkdir "$root"
ext="$root/extrinsics.yaml"
cp "$calibration" "$ext"
python3 "$workspace/tools/estimate_base_lidar.py" --bag "$bag" --topic /mapping/points --extrinsics "$ext"
python3 "$workspace/tools/make_glim_config.py" --bag "$bag" --dst "$root/glim_config" --mode "$mode"
ros2 run glim_ros glim_rosbag "$bag" --ros-args -p "config_path:=$root/glim_config" -p "dump_path:=$root/dump" -p auto_quit:=true
python3 "$workspace/tools/glim_to_map.py" --dump "$root/dump" --out "$map" --extrinsics "$ext"
cp "$ext" "$map/extrinsics.yaml"
