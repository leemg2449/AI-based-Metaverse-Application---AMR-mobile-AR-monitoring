#!/usr/bin/env bash
set -eo pipefail
workspace=$(cd "$(dirname "$0")/.." && pwd)
if (( $# < 1 || $# > 4 )); then
  echo "사용법: $0 <RGB-D bag> [맵 이름] [auto|cpu|cuda] [superpoint_pool|megaloc]"
  exit 2
fi
bag=$(realpath -e -- "$1")
name=${2:-$(basename "$bag")}
device=${3:-auto}
retrieval=${4:-superpoint_pool}
[[ "$name" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "맵 이름에는 영문, 숫자, - 및 _를 사용하세요."; exit 2; }
[[ "$retrieval" == superpoint_pool || "$retrieval" == megaloc ]] || { echo "지원되지 않는 검색 모델입니다."; exit 2; }
python="$workspace/.venv/bin/python"
map_dir="$workspace/data/map/$name"
traj="$map_dir/traj_lidar_map.tum"
ext="$map_dir/extrinsics.yaml"
out="$workspace/data/vdb/$name"
if [[ ! -f "$traj" || ! -f "$ext" ]]; then
  echo "LiDAR 맵의 궤적과 보정 파일이 필요합니다. $map_dir"
  exit 1
fi
if [[ -e "$out" ]]; then
  echo "기존 시각 맵이 있습니다. $out"
  exit 1
fi
case "$device" in
  auto) device=$("$python" -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")') ;;
  cpu|cuda) ;;
  *) echo "장치는 auto, cpu 또는 cuda를 지정하세요."; exit 2 ;;
esac
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=1
stage=$(mktemp -d "$workspace/data/vdb/.$name.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
echo "시각 맵 생성 장치 $device, 이미지 검색 $retrieval"
"$python" "$workspace/tools/build_vis_db.py" --bag "$bag" --traj "$traj" --extrinsics "$ext" --out "$stage" --device "$device" --retrieval "$retrieval"
mv -T -- "$stage" "$out"
echo "시각 맵 저장 경로 $out"
