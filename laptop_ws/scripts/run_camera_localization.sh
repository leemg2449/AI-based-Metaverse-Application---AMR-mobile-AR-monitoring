#!/usr/bin/env bash
set -e

workspace=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$workspace/scripts/env.sh" cpu
for arg in "$@"; do
  case "$arg" in
    --patrol-map-frame|--patrol-map-frame=*) patrol_mode=1; break ;;
  esac
done
if [[ ${patrol_mode:-0} == 1 ]]; then
  if [[ ${ROS_LOCALHOST_ONLY:-0} == 1 ]]; then
    echo '[patrol] ROS_LOCALHOST_ONLY=1. Use the laptop terminal configured for the robot DDS network.' >&2
    exit 2
  fi
else
  unset CYCLONEDDS_URI
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_LOCALHOST_ONLY=1
fi

source "$workspace/scripts/env_cuvslam.sh"

exec "$workspace/.venv/bin/python" "$workspace/ar_localizer/run_ar.py" --config "$workspace/data/extensions/mapping_01_final_add_03_xaligned/config.yaml" --rviz "$@"
