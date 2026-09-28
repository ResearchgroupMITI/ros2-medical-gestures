#!/usr/bin/env python3

from typing import List, Optional

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from cv_bridge import CvBridge

from sensor_msgs.msg import Image
from msr_gesture_msgs.msg import DetectionResult, Gesture, Gestures
from msr_gesture_msgs.msg import HandLandmarksDetectionResult

# Import your unified detector
from msr_gesture.hand_landmarks_detection import HandLandmarksDetection
from msr_gesture.gesture_detection_mediapipe import MediaPipeGestureDetection

class GestureDetectionNode(Node):
    def __init__(self) -> None:
        super().__init__("gesture_detection_node")

        # REMOVE: You don't need to load the heavy detector here 
        # because you are receiving processed results from the other node.
        # self.detector = HandLandmarksDetection(...) 

        # KEEP: Only the classifier is needed
        self.classifier = MediaPipeGestureDetection()

        qos = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT)
        self.subscription = self.create_subscription(
            HandLandmarksDetectionResult, 
            "hand_landmarks/detection_results", 
            self.cb, 
            qos
        )
        self.publisher = self.create_publisher(DetectionResult, "gesture_detection/detection_result", 10)

    def cb(self, hand_results: HandLandmarksDetectionResult) -> None:
        """Processes incoming hand landmarks and classifies gestures."""
        try:
            # Classify using the persistent classifier instance
            detection_result = self.classifier.detect_gesture(hand_results)
            
            # Map detection results to the MSR Gesture message format
            gestures = Gestures()
            for result in detection_result.gestures:
                gestures.gestures.append(
                    Gesture(
                        gesture=result.gesture,
                        handedness=result.handedness,
                    )
                )
            
            # Publish
            self.publisher.publish(DetectionResult(gestures=gestures))
            
        except Exception as e:
            self.get_logger().error(f"Gesture classification failed: {e}")

def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = GestureDetectionNode()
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