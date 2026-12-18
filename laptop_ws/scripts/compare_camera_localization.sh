#!/usr/bin/env bash
set -eo pipefail

if (( $# != 2 && $# != 4 )); then
    printf 'Usage: %s BAG OUTPUT_DIRECTORY [BLACKOUT_START_S BLACKOUT_END_S]\n' "$0" >&2
    exit 2
fi
workspace=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bag=$(realpath -e -- "$1")
out=$(realpath -m -- "$2")
source "$workspace/scripts/env.sh" cpu
source "$workspace/scripts/env_cuvslam.sh"
python="$workspace/.venv/bin/python"

nvidia-smi -L
mkdir -p -- "$out"
run_pair() {
    local dest=$1
    shift
    mkdir -- "$dest"
    "$python" "$workspace/tools/replay_cuvslam.py" "$bag" --native-slam --out "$dest/native.csv" "$@"
    "$python" "$workspace/tools/replay_cuvslam.py" "$bag" --project --vio-input "$dest/native.csv" --out "$dest/project.csv" "$@"
}

normal="$out/normal"
run_pair "$normal"
event_args=()
events="$bag/shake_events.csv"
if [[ -f "$events" ]]; then
    event_args+=(--events "$events")
fi
reference_args=()
if [[ -f "$bag/lidar_camera_reference.csv" ]]; then
    reference_args+=(--lidar-reference "$bag/lidar_camera_reference.csv")
fi
"$python" "$workspace/tools/summarize_camera_comparison.py" --native "$normal/native.csv" --project "$normal/project.csv" --out "$normal" "${reference_args[@]}" "${event_args[@]}"

if (( $# == 4 )); then
    blackout="$out/blackout"
    run_pair "$blackout" --blackout "$3" "$4"
    if (( ${#reference_args[@]} == 0 )); then
        reference_args+=(--reference "$normal/project.csv")
    fi
    "$python" "$workspace/tools/summarize_camera_comparison.py" --native "$blackout/native.csv" --project "$blackout/project.csv" "${reference_args[@]}" --blackout "$3" "$4" --out "$blackout"
fi
