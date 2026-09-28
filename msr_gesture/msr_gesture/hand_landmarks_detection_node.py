#!/usr/bin/env python3

"""
hand_landmarks_detection_node.py
-------------------------------
ROS2 Node for detecting hand landmarks from images.
Supports dynamic backend switching (MediaPipe/YOLO) via ROS2 parameters.
"""

from typing import Any, Callable, List, Optional, Union

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from sensor_msgs.msg import Image

from msr_gesture_msgs.msg import HandLandmarks, HandLandmarksDetectionResult
from msr_gesture.drawing_gestures import DrawingGestures
from msr_gesture.gesture_detection_dataclass import DetectedHandLandmarks
from msr_gesture.gesture_detection_enums import HandednessEnum
from msr_gesture.hand_landmarks_detection import HandLandmarksDetection

class HandLandmarksDetectionNode(Node):
    """
    Node for detecting hand landmarks from images using a configurable engine.
    """
    def __init__(self) -> None:
        super().__init__("hand_landmarks_detection_node")

        # 1. Declare Parameters
        self.declare_parameter("publish_gesture_image", True)
        self.declare_parameter("topic_image", "/camera/camera/color/image_raw")
        self.declare_parameter("detector_backend", "mediapipe")
        self.declare_parameter("yolo_model_path", "")
        self.declare_parameter("mediapipe_min_detection_confidence", 0.7)
        self.declare_parameter("mediapipe_min_tracking_confidence", 0.5)
        self.declare_parameter("yolo_conf_threshold", 0.7)
        self.declare_parameter("yolo_iou_threshold", 0.4)

        publish_gesture_image = self.get_parameter("publish_gesture_image").value
        topic_image = self.get_parameter("topic_image").value
        backend = self.get_parameter("detector_backend").value
        yolo_path = self.get_parameter("yolo_model_path").value
        mediapipe_min_detection_confidence = self.get_parameter("mediapipe_min_detection_confidence").value
        mediapipe_min_tracking_confidence = self.get_parameter("mediapipe_min_tracking_confidence").value
        yolo_conf_threshold = self.get_parameter("yolo_conf_threshold").value
        yolo_iou_threshold = self.get_parameter("yolo_iou_threshold").value

        # 2. Setup Subscription
        subscriber_list = [Subscriber(self, Image, topic_image)]
        synchronizer = ApproximateTimeSynchronizer(subscriber_list, queue_size=30, slop=0.01)
        synchronizer.registerCallback(self.image_call_back)

        # 3. Setup Publishers
        self.publisher = self.create_publisher(HandLandmarksDetectionResult, "hand_landmarks/detection_results", 10)
        if publish_gesture_image:
            self.image_publisher = self.create_publisher(Image, "hand_landmarks/image", 10)

        self.bridge = CvBridge()
        self.drawing_gestures = DrawingGestures()
        self.publish_gesture_image = publish_gesture_image

        # 4. Initialize Unified Detector Engine
        self.get_logger().info(f"Initializing detector backend: {backend}")
        self.detector = HandLandmarksDetection(
            self.get_logger(),
            backend=backend,
            yolo_model_path=yolo_path if yolo_path else None,
            mediapipe_min_detection_confidence=mediapipe_min_detection_confidence,
            mediapipe_min_tracking_confidence=mediapipe_min_tracking_confidence,
            yolo_conf_threshold=yolo_conf_threshold,
            yolo_iou_threshold=yolo_iou_threshold,
            num_hands=2,
            running_mode="VIDEO",
        )

    def image_call_back(self, image_msg: Image) -> None:
        """Callback for processing images through the detector engine."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(image_msg, "rgb8")
            
            # Use unified detector
            (results, _) = self.detector.detect_hand_landmarks_from_image(cv_image)
            
            formatted_list = self._format_results_to_msg(results, image_msg)

            if formatted_list:
                self.publisher.publish(
                    HandLandmarksDetectionResult(
                        header=image_msg.header,
                        hand_landmarks_list=formatted_list,
                    )
                )

            # Debug Visualization
            if self.publish_gesture_image:
                if formatted_list:
                    for res in formatted_list:
                        landmarks = self.detector.convert_pose_array_to_landmark_list_in_image(
                            res.hand_landmarks, cv_image
                        )
                        cv_image = self.drawing_gestures.draw_hand_landmarks(cv_image, landmarks)
                self.image_publisher.publish(self.bridge.cv2_to_imgmsg(cv_image, "rgb8"))
                
        except Exception as e:
            self.get_logger().error(f"Inference failed: {e}")

    def _format_results_to_msg(self, results: List[DetectedHandLandmarks], image_msg: Image) -> List[HandLandmarks]:
        """Formats detection results into ROS messages."""
        output = []
        for res in results:
            if res.handedness is not None and res.hand_landmarks is not None:
                msg = HandLandmarks()
                msg.handedness = res.handedness
                msg.hand_landmarks = self.detector.convert_normalizedlandmarkslist_to_pose_array(
                    res.hand_landmarks, image_msg.header
                )
                msg.hand_world_landmarks = self.detector.convert_normalizedlandmarkslist_to_pose_array(
                    res.hand_world_landmarks, image_msg.header
                )
                output.append(msg)
        return output

def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = HandLandmarksDetectionNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()