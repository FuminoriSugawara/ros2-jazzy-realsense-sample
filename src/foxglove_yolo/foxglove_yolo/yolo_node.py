#!/usr/bin/env python3
"""ROS 2 node that runs YOLO detection and publishes Foxglove annotations."""
from __future__ import annotations
import threading
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import rclpy
from builtin_interfaces.msg import Time
from cv_bridge import CvBridge
from foxglove_msgs.msg import Color, ImageAnnotations, Point2, PointsAnnotation, TextAnnotation
from rclpy.node import Node
from rclpy.qos import QoSPresetProfiles
from sensor_msgs.msg import Image
from vision_msgs.msg import (
    BoundingBox2D,
    Detection2D,
    Detection2DArray,
    ObjectHypothesisWithPose,
    Point2D as VisionPoint2D,
    Pose2D as VisionPose2D,
)

COCO_CLASS_NAMES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


def _color(r: float, g: float, b: float, a: float = 1.0) -> Color:
    msg = Color()
    msg.r = float(r)
    msg.g = float(g)
    msg.b = float(b)
    msg.a = float(a)
    return msg


def _point(x: float, y: float) -> Point2:
    msg = Point2()
    msg.x = float(x)
    msg.y = float(y)
    return msg


class FoxgloveYoloNode(Node):
    """YOLO detector that emits ImageAnnotations and annotated frames for Foxglove."""

    def __init__(self) -> None:
        super().__init__("foxglove_yolo")
        # Parameters
        self.declare_parameter("model_path", "/opt/models/yolo_model.onnx")
        self.declare_parameter("image_topic", "/camera/color/image_raw")
        self.declare_parameter("detections_topic", "detections")
        self.declare_parameter("annotations_topic", "detections/annotations")
        self.declare_parameter("annotated_image_topic", "detections/image_annotated")
        self.declare_parameter("confidence_threshold", 0.35)
        self.declare_parameter("iou_threshold", 0.45)
        self.declare_parameter("img_size", 512)
        self.declare_parameter("device", "cpu")
        self.declare_parameter("publish_annotations", True)
        self.declare_parameter("publish_detections", True)
        self.declare_parameter("publish_annotated_image", True)
        self.declare_parameter("annotation_color_rgba", [0.0, 1.0, 0.0, 1.0])
        self.declare_parameter("annotation_fill_alpha", 0.15)
        self.declare_parameter("font_size", 18.0)
        self.declare_parameter("skip_if_busy", True)
        self.declare_parameter("class_whitelist", [])

        model_path = self.get_parameter("model_path").get_parameter_value().string_value
        self.image_topic = self.get_parameter("image_topic").get_parameter_value().string_value
        self.detections_topic = self.get_parameter("detections_topic").get_parameter_value().string_value
        self.annotations_topic = self.get_parameter("annotations_topic").get_parameter_value().string_value
        self.annotated_image_topic = self.get_parameter("annotated_image_topic").get_parameter_value().string_value
        self.confidence_threshold = float(self.get_parameter("confidence_threshold").value)
        self.iou_threshold = float(self.get_parameter("iou_threshold").value)
        self.img_size = int(self.get_parameter("img_size").value)
        self.device = self.get_parameter("device").get_parameter_value().string_value or "cpu"
        self.publish_annotations = bool(self.get_parameter("publish_annotations").value)
        self.publish_detections = bool(self.get_parameter("publish_detections").value)
        self.publish_annotated_image = bool(self.get_parameter("publish_annotated_image").value)
        rgba_param = self.get_parameter("annotation_color_rgba").get_parameter_value().double_array_value
        self.annotation_color_rgba = [float(v) for v in rgba_param] or [0.0, 1.0, 0.0, 1.0]
        if len(self.annotation_color_rgba) < 4:
            self.annotation_color_rgba.extend([1.0] * (4 - len(self.annotation_color_rgba)))
        self.annotation_color_rgba = self.annotation_color_rgba[:4]
        self.annotation_fill_alpha = float(self.get_parameter("annotation_fill_alpha").value)
        self.font_size = float(self.get_parameter("font_size").value)
        self.skip_if_busy = bool(self.get_parameter("skip_if_busy").value)
        whitelist_param = self.get_parameter("class_whitelist").get_parameter_value().string_array_value
        self.class_whitelist = set(whitelist_param)
        self.class_names = COCO_CLASS_NAMES
        self.input_size = (self.img_size, self.img_size)
        self.session: Optional[ort.InferenceSession] = None
        self.session_input_name = ""
        self.session_output_names: List[str] = []
        self.input_dtype = np.float32

        self.get_logger().info(
            "Loading YOLO model from %s (provider=%s, imgsz=%d)..." % (model_path, "CPUExecutionProvider", self.img_size)
        )
        self._load_session(model_path)
        self.bridge = CvBridge()
        self._lock = threading.Lock()

        qos = QoSPresetProfiles.SENSOR_DATA.value
        self.subscription = self.create_subscription(Image, self.image_topic, self._image_cb, qos)
        self.get_logger().info("Subscribed to %s" % self.image_topic)

        self.detections_pub = None
        if self.publish_detections:
            self.detections_pub = self.create_publisher(Detection2DArray, self.detections_topic, 10)

        self.annotations_pub = None
        if self.publish_annotations:
            self.annotations_pub = self.create_publisher(ImageAnnotations, self.annotations_topic, 10)

        self.annotated_image_pub = None
        if self.publish_annotated_image:
            self.annotated_image_pub = self.create_publisher(Image, self.annotated_image_topic, 10)

    # ------------------------------------------------------------------
    def _image_cb(self, msg: Image) -> None:
        lock_acquired = False
        if self.skip_if_busy:
            lock_acquired = self._lock.acquire(blocking=False)
            if not lock_acquired:
                return
        else:
            self._lock.acquire()
            lock_acquired = True

        if self.session is None:
            if lock_acquired:
                self._lock.release()
            return

        try:
            try:
                frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warning(f"Failed to convert image: {exc}")
                return

            boxes_data = self._run_inference(frame)
            boxes_data = [b for b in boxes_data if self._is_allowed(b[4])]

            if not boxes_data:
                if self.publish_annotated_image:
                    self._publish_passthrough_image(frame, msg.header)
                return

            stamped_now = msg.header.stamp if msg.header.stamp.sec or msg.header.stamp.nanosec else self.get_clock().now().to_msg()

            if self.detections_pub:
                det_msg = self._build_detections_msg(msg, boxes_data)
                self.detections_pub.publish(det_msg)

            if self.annotations_pub:
                annotations_msg = self._build_annotations_msg(boxes_data, stamped_now)
                self.annotations_pub.publish(annotations_msg)

            if self.annotated_image_pub:
                annotated = self._draw_annotations(frame.copy(), boxes_data)
                annotated_msg = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
                annotated_msg.header = msg.header
                self.annotated_image_pub.publish(annotated_msg)
        finally:
            if lock_acquired:
                self._lock.release()

    # ------------------------------------------------------------------
    def _is_allowed(self, cls_id: int) -> bool:
        if not self.class_whitelist:
            return True
        name = self._label_for(cls_id)
        return name in self.class_whitelist

    def _build_detections_msg(
        self,
        image_msg: Image,
        boxes: Sequence[Tuple[float, float, float, float, int, float]],
    ) -> Detection2DArray:
        array_msg = Detection2DArray()
        array_msg.header = image_msg.header
        for (x1, y1, x2, y2, cls_id, score) in boxes:
            det = Detection2D()
            det.header = image_msg.header
            bbox = BoundingBox2D()
            center = VisionPose2D()
            center.position = VisionPoint2D()
            center.position.x = float((x1 + x2) / 2.0)
            center.position.y = float((y1 + y2) / 2.0)
            center.theta = 0.0
            bbox.center = center
            bbox.size_x = float(abs(x2 - x1))
            bbox.size_y = float(abs(y2 - y1))
            det.bbox = bbox

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = self._label_for(cls_id)
            hyp.hypothesis.score = score
            det.results.append(hyp)
            array_msg.detections.append(det)
        return array_msg

    def _build_annotations_msg(
        self,
        boxes: Sequence[Tuple[float, float, float, float, int, float]],
        stamp: Time,
    ) -> ImageAnnotations:
        annotations = ImageAnnotations()
        rgba = self.annotation_color_rgba
        outline = _color(rgba[0], rgba[1], rgba[2], rgba[3])
        fill = _color(rgba[0], rgba[1], rgba[2], self.annotation_fill_alpha)
        text_color = _color(1.0, 1.0, 1.0, 1.0)
        background = _color(0.0, 0.0, 0.0, 0.6)

        for (idx, (x1, y1, x2, y2, cls_id, score)) in enumerate(boxes):
            pa = PointsAnnotation()
            pa.timestamp = stamp
            pa.type = PointsAnnotation.LINE_LOOP
            pa.points = [
                _point(x1, y1),
                _point(x2, y1),
                _point(x2, y2),
                _point(x1, y2),
            ]
            pa.outline_color = outline
            pa.fill_color = fill
            pa.thickness = 2.0
            annotations.points.append(pa)

            ta = TextAnnotation()
            ta.timestamp = stamp
            ta.position = _point(x1, max(0.0, y1 - 6))
            ta.text = f"{self._label_for(cls_id)} {score:.2f}"
            ta.font_size = self.font_size
            ta.text_color = text_color
            ta.background_color = background
            annotations.texts.append(ta)
        return annotations

    def _draw_annotations(
        self,
        frame: np.ndarray,
        boxes: Sequence[Tuple[float, float, float, float, int, float]],
    ) -> np.ndarray:
        outline_rgb = (
            int(self.annotation_color_rgba[2] * 255),
            int(self.annotation_color_rgba[1] * 255),
            int(self.annotation_color_rgba[0] * 255),
        )
        for (x1, y1, x2, y2, cls_id, score) in boxes:
            pt1 = (int(x1), int(y1))
            pt2 = (int(x2), int(y2))
            cv2.rectangle(frame, pt1, pt2, outline_rgb, 2)
            label = f"{self._label_for(cls_id)} {score:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            text_origin = (pt1[0], max(0, pt1[1] - baseline - 3))
            cv2.rectangle(
                frame,
                (text_origin[0], text_origin[1] - text_h - baseline),
                (text_origin[0] + text_w, text_origin[1] + baseline),
                (0, 0, 0),
                cv2.FILLED,
            )
            cv2.putText(
                frame,
                label,
                (text_origin[0], text_origin[1] - baseline // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return frame

    def _label_for(self, cls_id: int) -> str:
        idx = int(cls_id)
        if 0 <= idx < len(self.class_names):
            return self.class_names[idx]
        return f"class_{idx}"

    def _load_session(self, model_path: str) -> None:
        try:
            session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"Failed to load ONNX model {model_path}: {exc}")
            self.session = None
            return
        self.session = session
        session_input = session.get_inputs()[0]
        self.session_input_name = session_input.name
        self.session_output_names = [out.name for out in session.get_outputs()]
        input_type = session_input.type or ""
        if "float16" in input_type:
            self.input_dtype = np.float16
        else:
            self.input_dtype = np.float32
        input_shape = session_input.shape
        if len(input_shape) >= 4:
            height = input_shape[-2]
            width = input_shape[-1]
            if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
                self.input_size = (width, height)

    def _run_inference(self, frame: np.ndarray) -> List[Tuple[float, float, float, float, int, float]]:
        blob, scale, (dw, dh) = self._preprocess_frame(frame)
        try:
            outputs = self.session.run(self.session_output_names, {self.session_input_name: blob})
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"ONNXRuntime execution failed: {exc}") from exc

        preds = outputs[0]
        if preds.ndim == 3:
            preds = np.squeeze(preds, axis=0)
        if preds.shape[0] in (84, 85) and preds.shape[0] < preds.shape[1]:
            preds = preds.T
        return self._postprocess(preds, scale, (dw, dh), frame.shape[:2])

    def _preprocess_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        target_w, target_h = self.input_size
        height, width = frame.shape[:2]
        scale = min(target_w / width, target_h / height)
        new_w, new_h = int(width * scale), int(height * scale)
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        dw = (target_w - new_w) // 2
        dh = (target_h - new_h) // 2
        canvas[dh : dh + new_h, dw : dw + new_w, :] = resized
        blob = canvas.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        if self.input_dtype == np.float16:
            blob = blob.astype(np.float16)
        return blob, scale, (dw, dh)

    def _postprocess(
        self,
        predictions: np.ndarray,
        scale: float,
        dwdh: Tuple[float, float],
        original_shape: Tuple[int, int],
    ) -> List[Tuple[float, float, float, float, int, float]]:
        detections: List[Tuple[float, float, float, float, int, float]] = []
        dw, dh = dwdh
        height, width = original_shape
        boxes: List[List[int]] = []
        scores: List[float] = []
        class_ids: List[int] = []

        if predictions.ndim == 1:
            predictions = np.expand_dims(predictions, axis=0)

        for row in predictions:
            if row.shape[0] < 6:
                continue
            obj = row[4]
            class_scores = row[5:]
            cls_id = int(np.argmax(class_scores))
            cls_score = float(class_scores[cls_id])
            score = float(obj * cls_score)
            if score < self.confidence_threshold:
                continue
            cx, cy, bw, bh = row[0], row[1], row[2], row[3]
            x = (cx - bw / 2 - dw) / scale
            y = (cy - bh / 2 - dh) / scale
            w = bw / scale
            h = bh / scale
            x = max(0.0, min(width - 1.0, x))
            y = max(0.0, min(height - 1.0, y))
            w = max(1.0, min(width - x, w))
            h = max(1.0, min(height - y, h))
            boxes.append([int(x), int(y), int(w), int(h)])
            scores.append(score)
            class_ids.append(cls_id)

        if not boxes:
            return detections

        indices = cv2.dnn.NMSBoxes(boxes, scores, self.confidence_threshold, self.iou_threshold)
        if len(indices) == 0:
            return detections
        for idx in np.array(indices).flatten().tolist():
            x, y, w, h = boxes[idx]
            detections.append((x, y, x + w, y + h, class_ids[idx], scores[idx]))
        return detections

    def _publish_passthrough_image(self, frame: np.ndarray, header) -> None:
        if not self.annotated_image_pub:
            return
        image_msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        image_msg.header = header
        self.annotated_image_pub.publish(image_msg)


def main(args: Optional[Sequence[str]] = None) -> None:
    rclpy.init(args=args)
    node = FoxgloveYoloNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:  # noqa: PERF203
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
