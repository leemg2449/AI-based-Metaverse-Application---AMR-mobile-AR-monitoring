#!/usr/bin/env bash
set -e
IDX=${1:-1}
OUT=~/amr_ar_ws/data/calib_bags/calib_$IDX
mkdir -p ~/amr_ar_ws/data/calib_bags
echo "[rec] -> $OUT : keep STILL for 3 s, then slowly rotate the robot +-20 deg for 15-20 s, then Ctrl+C"
ros2 bag record -o "$OUT" /ouster/points /camera/camera/color/image_raw /camera/camera/color/camera_info
