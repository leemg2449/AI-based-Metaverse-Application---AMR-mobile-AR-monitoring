#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
export PATH="/usr/bin:/bin:$PATH"
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/humble/setup.bash
export MAKEFLAGS=${MAKEFLAGS:--j4}
mode=${1:-cpu}
cuda_args=()
case "$mode" in
  cpu) cuda=OFF; suffix="" ;;
  gpu)
    toolkit=${AMR_CUDA_ROOT:-$HOME/lmg_ws/vendor/cuda-11.8}
    if [[ -x "$toolkit/bin/nvcc" ]]; then
      export PATH="$toolkit/bin:$PATH"
    fi
    nvcc=$(command -v nvcc) || { echo "nvcc를 찾을 수 없습니다."; exit 1; }
    cuda=ON; suffix="-gpu"
    cuda_args=(-DCMAKE_CUDA_COMPILER="$nvcc" -DCMAKE_CUDA_ARCHITECTURES="${AMR_CUDA_ARCH:-89}"
               -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON)
    source install/setup.bash
    ;;
  *) echo "사용법: $0 [cpu|gpu]"; exit 2 ;;
esac
build() {
  colcon --log-base "log${suffix}" build --build-base "build${suffix}" --install-base "install${suffix}" --symlink-install --parallel-workers "${BUILD_WORKERS:-2}" --packages-select "$@" --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_CUDA="$cuda" -DBUILD_TESTING=OFF "${cuda_args[@]}"
}
if [[ "$mode" == cpu ]]; then
  build iridescence gtsam_points ouster_sensor_msgs ouster_ros amr_mapping ar_platform
else
  build gtsam_points
fi
source "install${suffix}/local_setup.bash"
build glim glim_ros
