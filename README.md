# AMR 현장 점검을 위한 AI 기반 모바일 AR

AI-based Metaverse Application (2026 가을) 텀프로젝트 코드.

손에 든 RealSense D435i 카메라가 로봇과 같은 LiDAR 지도에서 위치를 찾고, 로봇이 ROS 2로 보내는 상태(위치, 주행 구간, 오차, 속도)를 카메라 영상 속 로봇 위에 AR로 표시한다.

- 카메라 추적: PyCuVSLAM 스테레오-관성 VIO
- 지도 보정·재측위: LiDAR 지도에 등록한 키프레임 DB + SuperPoint + LightGlue + PnP-RANSAC
- AR 표시: 로봇 박스, 주행 구간, 상태 카드, 화면 밖 화살표, LiDAR 지도와 깊이 영상으로 가림 처리

## 구성

```
platform_ws/   로봇 PC (Husky AMR, Ouster OS1-32)
  src/kitech_patrol                순찰 주행, /kitech/patrol/ar_status(PatrolStatus, 5 Hz) 발행, RViz 상태 표시
  src/kitech_patrol_interfaces     PatrolStatus 메시지
  src/kitech_localization_bringup  Ouster + LiDAR 측위 실행, 차체 점 필터
  src/kitech_can                   Husky CAN 주행 명령
  src/kitech_msgs                  로봇 공용 메시지
laptop_ws/     노트북 (RealSense D435i, NVIDIA GPU)
  ar_localizer/                    카메라 측위와 AR 실행 (run_ar.py)
  tools/, scripts/                 지도·시각 DB 생성, 외부 보정, PyCuVSLAM 비교 실험
  src/                             ROS 2 패키지 (ar_platform, amr_mapping, ar_rviz_overlay, kitech_patrol_interfaces)
```

지도, 시각 DB, bag 파일은 용량 때문에 넣지 않았다.

## 로봇 PC

Ubuntu 22.04, ROS 2 Humble. 아래 외부 패키지를 `platform_ws/src`에 받아 함께 빌드한다.

| 패키지 | 저장소 | 사용한 커밋 |
|---|---|---|
| lidar_localization_ros2 | https://github.com/rsasaki0109/lidar_localization_ros2 | 285070f |
| ndt_omp_ros2 | https://github.com/rsasaki0109/ndt_omp_ros2 (humble) | 17ce1e1 |
| ouster-ros | https://github.com/ouster-lidar/ouster-ros (ros2) | bbe9a89 |
| ros2_socketcan | https://github.com/autowarefoundation/ros2_socketcan | e2aa814 |

```bash
cd platform_ws
colcon build --symlink-install
source install/setup.bash
ros2 run kitech_patrol route_editor --map MAP.ply --route patrol.json
ros2 launch kitech_patrol ouster_localization.launch.py map_path:=MAP.ply
ros2 launch kitech_patrol husky_drive.launch.py map_path:=MAP.ply route_path:=patrol.json live:=true
```

`live:=false`로 실행하면 주행 명령을 보내지 않고 경로와 상태만 확인한다.

## 노트북

Ubuntu 22.04, ROS 2 Humble, Python 3.10, RTX 4060 Laptop에서 시험했다.

```bash
cd laptop_ws
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -r requirements-laptop.txt
.venv/bin/pip install git+https://github.com/cvg/LightGlue.git
bash scripts/build.sh cpu
```

PyCuVSLAM은 https://github.com/nvidia-isaac/cuVSLAM 의 릴리스 wheel(cp310, CUDA 12)을 설치한다. 지도 작성에는 GLIM, gtsam_points, ouster-ros를 `laptop_ws/src`에 받아 함께 빌드한다.

지도와 시각 DB 만들기 (카메라를 로봇에 고정하고 주행하며 기록):

```bash
source scripts/env.sh cpu
ros2 launch ar_platform mapping_sensors.launch.py
bash scripts/record_mapping_checked.sh mapping_01 240
bash scripts/create_map.sh data/bags/mapping_01 gpu
bash scripts/create_visual_map.sh data/bags/mapping_01
```

실행 (로봇 PC에서 측위와 순찰을 켠 뒤 같은 ROS 2 네트워크에서):

```bash
ROS_LOCALHOST_ONLY=0 bash scripts/run_camera_localization.sh --config data/extensions/mapping_custom_01/config.yaml --patrol-map-frame current --preview-fps 10
```

## 비교 실험 (영상 가림 후 복구)

```bash
python tools/replay_cuvslam.py BAG --native-slam --out blackout/native.csv --blackout 25 30 --blackout 55 60 --blackout 85 90
python tools/replay_cuvslam.py BAG --project --vio-input blackout/native.csv --out blackout/project.csv --blackout 25 30 --blackout 55 60 --blackout 85 90
```

정상 주행과 가림 실험을 한 번에 돌리고 요약하려면 `scripts/compare_camera_localization.sh`를 쓴다.
