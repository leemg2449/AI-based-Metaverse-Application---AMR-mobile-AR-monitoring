#!/usr/bin/env bash
set -eo pipefail
workspace=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
name=${1:-mapping_$(date +%Y%m%d_%H%M%S)}
seconds=${2:-0}
output_dir=${3:-$workspace/data/bags}
mode=${4:-rgbd}
if (( $# > 4 )) || [[ ! "$name" =~ ^[A-Za-z0-9_-]+$ || ! "$seconds" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "사용법: $0 <bag 이름> [녹화 시간(초), 0=수동 종료] [저장 상위 디렉터리] [rgbd|lidar]"
  exit 2
fi
case "$mode" in
  rgbd) rgbd=true; audit_args=(); estimated_mib=52 ;;
  lidar) rgbd=false; audit_args=(--lidar-only); estimated_mib=20 ;;
  *) echo '모드는 rgbd 또는 lidar입니다.'; exit 2 ;;
esac
output_dir=$(realpath -e -- "$output_dir")
[[ -d "$output_dir" ]] || { echo "디렉터리가 필요합니다. $output_dir"; exit 2; }
free_mib=$(df -Pm -- "$output_dir" | awk 'NR==2 {print $4}')
required_mib=$(( 5120 + estimated_mib * seconds ))
if (( free_mib < required_mib )); then
  echo "저장 공간이 부족합니다. 남은 ${free_mib} MiB, 필요한 여유 ${required_mib} MiB. 다른 SSD를 지정하세요."
  exit 1
fi
out="$output_dir/$name"
[[ ! -e "$out" ]] || { echo "이미 존재합니다. $out"; exit 1; }
source "$workspace/scripts/env.sh" cpu
unset CYCLONEDDS_URI
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_LOCALHOST_ONLY=1
recorder=$(ros2 pkg prefix amr_mapping)/lib/amr_mapping/mapping_recorder
trap ':' INT
status=0
"$recorder" --ros-args -p "output:=$out" -p "rgbd:=$rgbd" -p "duration_s:=${seconds}.0" || status=$?
trap - INT
if [[ -f "$out/metadata.yaml" ]]; then
  "$workspace/.venv/bin/python" "$workspace/tools/check_mapping_bag.py" "$out" "${audit_args[@]}" | tee "$out/quality.txt" || {
    echo "bag을 보존했습니다. 검사 결과 $out/quality.txt"
    exit 1
  }
fi
exit "$status"
