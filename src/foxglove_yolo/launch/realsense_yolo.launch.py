"""Launch RealSense + YOLO detector that publishes Foxglove-friendly topics."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    model_path = LaunchConfiguration("model_path")
    image_topic = LaunchConfiguration("image_topic")
    annotated_topic = LaunchConfiguration("annotated_image_topic")
    annotations_topic = LaunchConfiguration("annotations_topic")
    detections_topic = LaunchConfiguration("detections_topic")
    start_realsense = LaunchConfiguration("start_realsense")
    foxglove_port = LaunchConfiguration("foxglove_port")
    foxglove_compression = LaunchConfiguration("foxglove_use_compression")

    declarations = [
        DeclareLaunchArgument(
            "model_path",
            default_value="/opt/models/yolo_model.onnx",
            description="Path to YOLO ONNX model (*.onnx)",
        ),
        DeclareLaunchArgument(
            "image_topic",
            default_value="/camera/realsense2_camera/color/image_raw",
            description="Input image topic for YOLO",
        ),
        DeclareLaunchArgument(
            "annotations_topic",
            default_value="/detections/annotations",
            description="Output Foxglove annotations topic",
        ),
        DeclareLaunchArgument(
            "annotated_image_topic",
            default_value="/detections/image_annotated",
            description="Output topic for annotated images",
        ),
        DeclareLaunchArgument(
            "detections_topic",
            default_value="/detections/vision",
            description="Output topic for vision_msgs/Detection2DArray",
        ),
        DeclareLaunchArgument(
            "start_realsense",
            default_value="true",
            description="Launch realsense2_camera driver inside this launch file",
        ),
        DeclareLaunchArgument(
            "foxglove_port",
            default_value="8765",
            description="TCP port for foxglove_bridge WebSocket server",
        ),
        DeclareLaunchArgument(
            "foxglove_use_compression",
            default_value="true",
            description="Enable compression in foxglove_bridge",
        ),
    ]

    camera_node = Node(
        package="realsense2_camera",
        executable="realsense2_camera_node",
        name="realsense2_camera",
        output="screen",
        condition=IfCondition(start_realsense),
        parameters=[
            {"enable_sync": False},
            {"publish_tf": True},
            {"pointcloud.enable": False},
            {"enable_depth": True},
            {"enable_infra1": True},
            {"enable_infra2": True},
            {"enable_gyro": False},
            {"enable_accel": False},
            {"rgb_camera.color_profile": "640x480x15"},
            {"rgb_camera.color_format": "YUYV"},
            {"depth_module.depth_profile": "640x480x15"},
            {"depth_module.infra_profile": "640x480x15"},
            {"align_depth.enable": True},
        ],
    )

    yolo_node = Node(
        package="foxglove_yolo",
        executable="foxglove_yolo_node",
        name="foxglove_yolo",
        output="screen",
        parameters=[
            {
                "model_path": model_path,
                "image_topic": image_topic,
                "annotated_image_topic": annotated_topic,
                "annotations_topic": annotations_topic,
                "detections_topic": detections_topic,
                "publish_annotations": True,
                "publish_annotated_image": True,
                "publish_detections": True,
            }
        ],
    )

    foxglove_node = Node(
        package="foxglove_bridge",
        executable="foxglove_bridge",
        name="foxglove_bridge",
        output="screen",
        parameters=[
            {
                "port": foxglove_port,
                "use_compression": foxglove_compression,
                "send_buffer_limit_bytes": 16_000_000,
            }
        ],
        remappings=[
            ("tf", "/tf"),
            ("tf_static", "/tf_static"),
        ],
    )

    return LaunchDescription([*declarations, camera_node, yolo_node, foxglove_node])
