#!/usr/bin/env bash
amr_mapping_env() {
  local workspace install_dir
  workspace=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
  case "${1:-cpu}" in
    cpu) install_dir=install ;;
    gpu) install_dir=install-gpu ;;
    *) echo "사용법: source scripts/env.sh [cpu|gpu]"; return 2 ;;
  esac
  if [[ ! -f "$workspace/$install_dir/setup.bash" ]]; then
    echo "빌드 환경을 찾을 수 없습니다. $workspace/$install_dir"
    return 1
  fi
  unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
  source "$workspace/$install_dir/setup.bash"
}
amr_mapping_env "$@"
