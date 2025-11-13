# ROS 2 Jazzy RealSense + YOLO (Docker Compose 実行例)

このリポジトリでは Docker Compose を使って RealSense カメラと `foxglove_yolo` ノードをまとめて起動できます。以下は最低限の操作手順です。

## 前提

- `docker compose` が動作する環境
- `compose.yaml` がカレントディレクトリにあること

## 共通準備

開発用イメージを含む全サービスを好きなタイミングで再ビルドできます。

```bash
docker compose build dev
```

## RealSense (UVC) + YOLO

```bash
# 必要に応じてビルド
docker compose build realsense-uvc-yolo

# バックグラウンド起動
docker compose up -d realsense-uvc-yolo

# コンテナ内でビルドと起動
docker compose exec realsense-uvc-yolo bash -lc "source /opt/ros/jazzy/setup.bash && \
  cd /workspaces/ros2 && \
  colcon build --packages-select foxglove_yolo --symlink-install && \
  source install/setup.bash && \
  ros2 launch foxglove_yolo realsense_yolo.launch.py \
    start_realsense:=true \
    model_path:=/opt/models/yolo_model.onnx"
```

## RealSense (rsusb) + YOLO

```bash
# 必要に応じてビルド
docker compose build realsense-rsusb-yolo

# バックグラウンド起動
docker compose up -d realsense-rsusb-yolo

# コンテナ内でビルドと起動
docker compose exec realsense-rsusb-yolo bash -lc "source /opt/ros/jazzy/setup.bash && \
  cd /workspaces/ros2 && \
  colcon build --packages-select foxglove_yolo --symlink-install && \
  source install/setup.bash && \
  ros2 launch foxglove_yolo realsense_yolo.launch.py \
    start_realsense:=true \
    model_path:=/opt/models/yolo_model.onnx"
```

## 終了

実行中のサービスをすべて止める場合:

```bash
docker compose down
```
