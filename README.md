# AMR 현장 점검을 위한 AI 기반 모바일 AR

AI-based Metaverse Application 텀프로젝트

손에 든 RealSense D435i로 로봇과 같은 LiDAR 지도에서 위치를 찾고, 로봇 상태를 카메라 영상 위에 AR 표시

- `platform_ws` : 로봇 PC (순찰 주행, LiDAR 측위, PatrolStatus 발행)
- `laptop_ws` : 노트북 (카메라 측위, AR 표시, 지도/시각 DB 생성)

Ubuntu 22.04, ROS 2 Humble

## 영상

- [최종 시연 (3배속)](media/final_demo_3x.mp4)
- [복도 가림 실험, 궤적 비교 (4배속)](media/occlusion_corridor.mp4)

## 로봇 PC

외부 패키지: lidar_localization_ros2, ndt_omp_ros2, ouster-ros, ros2_socketcan

```bash
cd platform_ws
colcon build --symlink-install
source install/setup.bash
ros2 run kitech_patrol route_editor --map MAP.ply --route patrol.json
ros2 launch kitech_patrol ouster_localization.launch.py map_path:=MAP.ply
ros2 launch kitech_patrol husky_drive.launch.py map_path:=MAP.ply route_path:=patrol.json live:=true
```

## 노트북

```bash
cd laptop_ws
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -r requirements-laptop.txt
.venv/bin/pip install git+https://github.com/cvg/LightGlue.git
bash scripts/build.sh cpu
```

지도, 시각 DB 생성

```bash
source scripts/env.sh cpu
ros2 launch ar_platform mapping_sensors.launch.py
bash scripts/record_mapping_checked.sh mapping_01 240
bash scripts/create_map.sh data/bags/mapping_01 gpu
bash scripts/create_visual_map.sh data/bags/mapping_01
```

실행

```bash
ROS_LOCALHOST_ONLY=0 bash scripts/run_camera_localization.sh --config data/extensions/mapping_custom_01/config.yaml --patrol-map-frame current --preview-fps 10
```
