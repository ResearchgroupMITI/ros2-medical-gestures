#!/usr/bin/env python3

# =============================================================================
#  gesture_detection_action.py
#  ---------------------------------------------------------------------------
#  ROS2 Action Server Node for Hand Gesture Detection
#
#  This node provides an action interface for gesture detection using various
#  hand landmark backends (MediaPipe, YOLO, etc.). It subscribes to an image
#  topic, detects hand landmarks, classifies gestures, and publishes results.
#
#  Author: Sonja Stabenow
#  Date: 14.02.2026
#  License: Apache 2.0
# =============================================================================

"""
gesture_detection_action.py
--------------------------
ROS2 Action Server Node for Hand Gesture Detection.

Provides an action interface for gesture detection using hand landmark backends (MediaPipe, YOLO, etc.).
Subscribes to an image topic, detects hand landmarks, classifies gestures, and publishes results.
"""


from typing import Any, Callable, List, Optional, Tuple, Union

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup

from rclpy.action import ActionServer, CancelResponse, GoalResponse
from msr_gesture_msgs.action import GetHandGesture
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import numpy as np
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
import time
import traceback
import copy
import threading

# Internal imports from your package
from msr_gesture.gesture_detection_enums import GestureEnum
from msr_gesture.hand_landmarks_detection import HandLandmarksDetection
from msr_gesture.gesture_detection_mediapipe import MediaPipeGestureDetection 
from msr_gesture.drawing_gestures import DrawingGestures
from msr_gesture.gesture_detection_enums import HandednessEnum
from msr_gesture.gesture_detection_dataclass import DetectedHandLandmarks

from msr_gesture_msgs.msg import HandLandmarks, HandLandmarksDetectionResult
from msr_gesture_msgs.msg import DetectionResult, Gesture, Gestures
from rclpy.executors import MultiThreadedExecutor

import asyncio

class GestureActionNode(Node):
    def __init__(self, **kwargs):
        """
        Initialize the GestureActionNode.
        Sets up parameters, publishers, subscribers, and the action server.
        """
        super().__init__('gesture_action_node', **kwargs)
        self.get_logger().info("[msr_gesture]: Node launched")
        self.get_logger().info(f"[msr_gesture]: Node Namespace is '{self.get_namespace()}'")

        # Declare and retrieve required parameters
        self.declare_parameter("topic_image", rclpy.Parameter.Type.STRING)
        self.topic_image = self.get_parameter("topic_image").value
        if not self.topic_image:
            self.get_logger().error("CRITICAL: 'topic_image' not set in YAML!")
            raise rclpy.exceptions.ParameterUninitializedException("topic_image")

        self.topic_hand_poses = self.declare_parameter("topic_hand_poses", "hand_pose_detection").value
        self.publish_gesture_image = self.declare_parameter("publish_gesture_image", True).value

        # Detector backend and model path parameters
        self.declare_parameter("detector_backend", "mediapipe")
        detector_backend = self.get_parameter("detector_backend").value
        self.declare_parameter("yolo_model_path", "")
        yolo_path = self.get_parameter("yolo_model_path").value
        self.declare_parameter("mediapipe_min_detection_confidence", 0.01)
        self.declare_parameter("mediapipe_min_tracking_confidence", 0.1)
        self.declare_parameter("yolo_conf_threshold", 0.01)
        self.declare_parameter("yolo_iou_threshold", 0.4)
        mediapipe_min_detection_confidence = self.get_parameter("mediapipe_min_detection_confidence").value
        mediapipe_min_tracking_confidence = self.get_parameter("mediapipe_min_tracking_confidence").value
        yolo_conf_threshold = self.get_parameter("yolo_conf_threshold").value
        yolo_iou_threshold = self.get_parameter("yolo_iou_threshold").value

        # Threading and detector lock for safe concurrent access
        self.detector_lock = threading.RLock()
        self._last_detector_reinit = 0.0
        self._detector_reinit_cooldown = 1.0  # seconds

        # Initialize hand landmark detector under lock
        with self.detector_lock:
            self.hand_landmark_detection = HandLandmarksDetection(
                self.get_logger(),
                mediapipe_min_detection_confidence=mediapipe_min_detection_confidence,
                mediapipe_min_tracking_confidence=mediapipe_min_tracking_confidence,
                yolo_conf_threshold=yolo_conf_threshold,
                yolo_iou_threshold=yolo_iou_threshold,
                num_hands=2,
                running_mode="IMAGE",
                backend=detector_backend,
                yolo_model_path=yolo_path if yolo_path else None,
            )


        # Gesture classifier and drawing utilities
        self.gesture_classifier = MediaPipeGestureDetection()
        self.bridge = CvBridge()
        self.drawing_gestures = DrawingGestures()

        # Processing state
        self.processing_enabled = False
        self.latest_gesture = ["NOTHING"]
        self.gesture_event = threading.Event()
        self.detection_state = {"gestures": ["NOTHING"], "timestamp": self.get_clock().now()}

        # ROS2 QoS and callback group
        qos = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE)
        self.callback_group = ReentrantCallbackGroup()

        # Publishers for debug and result topics
        self.landmark_publisher = self.create_publisher(HandLandmarksDetectionResult, self.topic_hand_poses, qos)
        self.image_publisher = self.create_publisher(Image, 'gesture_image_debug', qos)
        self.result_publisher = self.create_publisher(DetectionResult, "gesture_detection_result", qos)

        # Image subscription
        self.image_subscriber = self.create_subscription(
            Image, self.topic_image, self.image_callback, qos,
            callback_group=self.callback_group
        )

        # Action server for gesture detection
        self._action_server = ActionServer(
            self, GetHandGesture, 'get_hand_gesture',
            execute_callback=self.execute_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.callback_group
        )

        # Image timeout monitoring
        self.latest_image_time = self.get_clock().now()
        self.image_timeout_sec = 5.0
        self.image_timeout_timer = self.create_timer(
            1.0, self.check_image_timeout, callback_group=self.callback_group
        )

        # thread synchronization variables
        self.lock_for_latest_image = threading.Lock()
        self.latest_cv_image = None
        
        # start dedicated background thread for inference
        self.is_background_thread_active = True
        self.inference_thread = threading.Thread(
            target=self.process_latest_image_loop,
            daemon=True
        )
        self.inference_thread.start()

    def goal_callback(self, goal_request):
        """
        Validate incoming action goal requests.
            ROS2 Action Server Node for hand gesture detection.
            Sets up parameters, publishers, subscribers, and the action server.
        """
        self.get_logger().info("[msr_gesture]: Received goal request")
        allowed_modes = [1, 2, 3]  # MODE_SINGLE_SHOT, MODE_WAIT_FOR_TARGET, MODE_CONTINUOUS
        if goal_request.mode not in allowed_modes:
            self.get_logger().error(
                f"[msr_gesture]: Goal Rejected - Invalid mode: {goal_request.mode}. "
                f"Expected one of {allowed_modes}."
            )
            return GoalResponse.REJECT
        if goal_request.mode == 2:
            if not goal_request.target_gestures:
                self.get_logger().error("[msr_gesture]: Goal Rejected - Mode 2 requires target_gestures!")
                return GoalResponse.REJECT
            # Check if all requested gestures exist in our Enum
            valid_names = [e.name for e in GestureEnum]
            for name in goal_request.target_gestures:
                if name not in valid_names:
                    self.get_logger().error(f"[msr_gesture]: Goal Rejected - Unknown gesture name: '{name}'")
                    self.get_logger().info(f"[msr_gesture]: Available gestures: {valid_names}")
                    return GoalResponse.REJECT
        if self.processing_enabled:
            self.get_logger().warn("[msr_gesture]: Rejecting goal: A gesture request is already active.")
            return GoalResponse.REJECT
        self.processing_enabled = True
        return GoalResponse.ACCEPT

    def cancel_callback(self, goal_handle):
        """
        Handle action goal cancellation requests.
        Disables processing and accepts the cancel request.
        """
        self.get_logger().info("[msr_gesture]: Received cancel request")
        self.processing_enabled = False
        return CancelResponse.ACCEPT

    def image_callback(self, msg):
        """
        Stores the most recent image and immediately yields the executor.
        Also records the time the image was received for pipeline timing.
        """
        if not self.processing_enabled:
            return
        cv_image_converted = self.bridge.imgmsg_to_cv2(msg, "rgb8")
        with self.lock_for_latest_image:
            self.latest_cv_image = cv_image_converted
            self.latest_image_time = self.get_clock().now()
            self.latest_image_header = msg.header
            # Record the time the image was received for pipeline timing
            self._last_pipeline_image_time = time.time()

    def process_latest_image_loop(self):
        """
        Continuously runs inference on the newest available image.
        """
        while self.is_background_thread_active and rclpy.ok():
            image_to_process = None
            header_to_process = None
            
            # safely extract and clear the latest image
            with self.lock_for_latest_image:
                if self.latest_cv_image is not None:
                    image_to_process = self.latest_cv_image
                    header_to_process = self.latest_image_header
                    self.latest_cv_image = None
            
            # execute inference if an image was available and processing is required
            if image_to_process is not None and self.processing_enabled:
                self.execute_inference_pipeline(image_to_process, header_to_process)
            else:
                # yield execution to prevent excessive cpu utilization
                time.sleep(0.01) 

    def execute_inference_pipeline(self, current_cv_image, current_header):
        """
        Wraps the landmark and gesture classification logic.
        Logs timing for hand landmark inference, gesture classification, and total pipeline.
        """
        try:
            pipeline_start = time.time()
            # create a dummy message to satisfy the existing function signature
            dummy_msg = Image(header=current_header)
            # Hand landmark inference timing
            hand_start = time.time()
            landmarks_list = self.get_hand_landmarks(current_cv_image, dummy_msg)
            hand_end = time.time()
            hand_duration = (hand_end - hand_start) * 1000.0
            self.get_logger().debug(f"[msr_gesture][TIMING] Hand landmark inference: {hand_duration:.2f} ms")
            detection_result_msg = HandLandmarksDetectionResult(
                header=current_header, 
                hand_landmarks_list=landmarks_list
            )
            # Gesture classification timing
            gesture_start = time.time()
            self.latest_gesture = self.classify_gesture(detection_result_msg)
            gesture_end = time.time()
            gesture_duration = (gesture_end - gesture_start) * 1000.0
            self.get_logger().debug(f"[msr_gesture][TIMING] Gesture classification: {gesture_duration:.2f} ms")
            # Total pipeline timing (from image received to gesture result)
            if hasattr(self, '_last_pipeline_image_time'):
                pipeline_total = (time.time() - self._last_pipeline_image_time) * 1000.0
                self.get_logger().debug(f"[msr_gesture][TIMING] Total pipeline (image to gesture): {pipeline_total:.2f} ms")
            self.gesture_event.set()
        except Exception as e:
            self.get_logger().error(f"[msr_gesture]: pipeline failed: {str(e)}")

    def check_image_timeout(self):
        """
        Periodically checks if images are being received in a timely manner.
        Logs an error if no image is received within the timeout period.
        """
        if self.processing_enabled:
            now = self.get_clock().now()
            elapsed = (now - self.latest_image_time).nanoseconds / 1e9
            if elapsed > self.image_timeout_sec:
                self.get_logger().error(f"[msr_gesture]: No image received on topic '{self.topic_image}' for {elapsed:.1f} seconds.")

    def get_hand_landmarks(self, cv_image, msg):
        """
        Detects hand landmarks in the provided OpenCV image.
        Handles detector errors and reinitialization if needed.
        Publishes debug images and landmark results only if enabled.
        Returns: formatted_hand_landmarks_list
        """
        try:
            inference_start = time.time()
            with self.detector_lock:
                try:
                    # Patch: get boxes as well
                    hand_landmarks_detection_result_list, _= self.hand_landmark_detection.detect_hand_landmarks_from_image(cv_image)
                    boxes=None
                except Exception as e:
                    err = str(e)
                    # Handle known MediaPipe graph/timestamp failure by reinitializing
                    if ("CalculatorGraph::Run" in err or "Packet timestamp mismatch" in err) and (time.time() - self._last_detector_reinit) > self._detector_reinit_cooldown:
                        self.get_logger().error(f"[msr_gesture]: MediaPipe graph failed: {err} — reinitializing detector")
                        self.get_logger().debug(traceback.format_exc())
                        self._last_detector_reinit = time.time()
                        try:
                            detector_backend = self.get_parameter("detector_backend").value
                            yolo_path = self.get_parameter("yolo_model_path").value
                            mediapipe_min_detection_confidence = self.get_parameter("mediapipe_min_detection_confidence").value
                            mediapipe_min_tracking_confidence = self.get_parameter("mediapipe_min_tracking_confidence").value
                            yolo_conf_threshold = self.get_parameter("yolo_conf_threshold").value
                            yolo_iou_threshold = self.get_parameter("yolo_iou_threshold").value
                            self.hand_landmark_detection = HandLandmarksDetection(
                                self.get_logger(),
                                mediapipe_min_detection_confidence=mediapipe_min_detection_confidence,
                                mediapipe_min_tracking_confidence=mediapipe_min_tracking_confidence,
                                yolo_conf_threshold=yolo_conf_threshold,
                                yolo_iou_threshold=yolo_iou_threshold,
                                num_hands=2,
                                running_mode="IMAGE",
                                backend=detector_backend,
                                yolo_model_path=yolo_path if yolo_path else None,
                            )
                        except Exception as e2:
                            self.get_logger().error(f"[msr_gesture]: Failed to reinit HandLandmarksDetection: {e2}")
                        return []
                    raise
            inference_end = time.time()
            inference_time_ms = (inference_end - inference_start) * 1000.0
            # Only print inference time here if not handled in image_callback
            # self.get_logger().info(f"[msr_gesture]: Inference time: {inference_time_ms:.2f} ms")
            formatted_hand_landmarks_list = self._format_hand_landmarks_detection_result_to_msg(
                hand_landmarks_detection_result_list, msg)
            if formatted_hand_landmarks_list:
                self.landmark_publisher.publish(HandLandmarksDetectionResult(header=msg.header, hand_landmarks_list=formatted_hand_landmarks_list))
            # Only draw and publish debug images if enabled
            if self.publish_gesture_image:
                debug_image = cv_image.copy() if formatted_hand_landmarks_list else cv_image
                if formatted_hand_landmarks_list:
                    # Draw hand landmarks
                    for detection_result in formatted_hand_landmarks_list:
                        landmarks_list = self.hand_landmark_detection.convert_pose_array_to_landmark_list_in_image(
                            detection_result.hand_landmarks, debug_image)
                        debug_image = self.drawing_gestures.draw_hand_landmarks(debug_image, landmarks_list)
                        # For MediaPipe, draw rectangle around landmarks
                        if boxes is None:
                            debug_image = self.drawing_gestures.draw_rectangle_around_landmarks(debug_image, landmarks_list, color=(227, 114, 34),thickness=4)
                        # For YOLO, draw bounding boxes
                        if boxes is not None and len(boxes) > 0:
                            debug_image = self.drawing_gestures.draw_bounding_boxes(debug_image, boxes)     
                self.image_publisher.publish(self.bridge.cv2_to_imgmsg(debug_image, "rgb8"))
            return formatted_hand_landmarks_list
        except Exception as e:
            self.get_logger().error(f"[msr_gesture]: Landmark detection failed: {str(e)}")
            self.get_logger().debug(traceback.format_exc())
            return []


   # Change this line:
    def classify_gesture(self, landmarks_msg: HandLandmarksDetectionResult) -> List[str]:
        """
        Classifies gestures from detected hand landmarks.
        Returns a list of gesture names as strings.
        Publishes the detection result.
        """
        detected_gesture_names = []
        try:
            # Avoid unnecessary deepcopy; use the message directly
            detection_result = self.gesture_classifier.detect_gesture(landmarks_msg)
            gestures_container = Gestures()
            for result in detection_result.gestures:
                gestures_container.gestures.append(
                    Gesture(gesture=result.gesture, handedness=result.handedness)
                )
                # Translate gesture ID to Enum name
                try:
                    name = GestureEnum(result.gesture).name
                    detected_gesture_names.append(name)
                except ValueError:
                    self.get_logger().warn(f"Unknown gesture ID: {result.gesture}")
                    detected_gesture_names.append(GestureEnum.NOTHING.name)
            self.result_publisher.publish(DetectionResult(gestures=gestures_container))
            detected_gesture_names = sorted(list(set(detected_gesture_names)))
            return detected_gesture_names if detected_gesture_names else [GestureEnum.NOTHING.name]
        except Exception as e:
            self.get_logger().error(f"Gesture classification pipeline failed: {e}")
            return [GestureEnum.NOTHING.name]




    def execute_callback(self, goal_handle):
        """
        Main action execution loop. Waits for gesture detection events and responds to goals.
        Handles all goal modes and manages feedback and result publishing.
        """
        self.gesture_event = threading.Event()
        self.processing_enabled = True
        self.get_logger().info('[msr_gesture]: Vision pipeline activated.')
        
        goal = goal_handle.request
        result = GetHandGesture.Result()
        consistent_count = 0
        
        try:
            while rclpy.ok():
                # Reduce wait timeout for more responsive action handling
                if not self.gesture_event.wait(timeout=0.2):
                    continue
                
                self.gesture_event.clear()
                
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                    result.success = False
                    self.processing_enabled = False
                    result.error_msg = "Goal canceled by client."
                    return result

                # Refactored from match/case to if/elif for Python 3.6 compatibility
                if goal.mode == GetHandGesture.Goal.MODE_SINGLE_SHOT:
                    # Return the first detected gesture (if not NOTHING)
                    primary_gesture = self.latest_gesture[0]
                    if primary_gesture != "NOTHING":
                        result.final_gesture = primary_gesture
                        result.success = True
                        goal_handle.succeed()
                        return result

                elif goal.mode == GetHandGesture.Goal.MODE_WAIT_FOR_TARGET:
                    # Wait for a target gesture to be detected consistently
                    feedback = GetHandGesture.Feedback()
                    feedback.current_gestures = self.latest_gesture
                    matches = [g for g in self.latest_gesture if g in goal.target_gestures]
                    
                    self.get_logger().debug(
                        f"[msr_gesture]: MODE_WAIT_FOR_TARGET matches={matches} "
                        f"consistent_count={consistent_count}"
                    )
                    
                    if matches and "NOTHING" not in matches:
                        consistent_count += 1
                        goal_handle.publish_feedback(feedback)
                        if consistent_count >= 2:
                            result.final_gesture = matches[0]
                            result.success = True
                            goal_handle.succeed()
                            return result
                    else:
                        consistent_count = 0

                elif goal.mode == GetHandGesture.Goal.MODE_CONTINUOUS_STREAM:
                    # Not implemented: continuous streaming mode
                    pass

        except Exception as e:
            self.get_logger().error(f"[msr_gesture]: Execute callback execution failed: {e}")
            self.get_logger().debug(traceback.format_exc())
            result.success = False
            result.error_msg = str(e)
            goal_handle.abort()
            return result
        finally:
            # Always clean up processing state
            self.processing_enabled = False
            self.latest_gesture = ["NOTHING"]
            self.get_logger().info('[msr_gesture]: Gesture pipeline deactivated.')
            
        return result

 




    def _format_hand_landmarks_detection_result_to_msg(
        self,
        detection_results_list: List[DetectedHandLandmarks],
        image_msg: Image,
        handedness: int = HandednessEnum.NEITHER.value,
    ) -> List[HandLandmarks]:
        """
        Converts a list of DetectedHandLandmarks to ROS2 HandLandmarks messages.
        Args:
            detection_results_list: List of DetectedHandLandmarks.
            image_msg: The original image message (for header).
            handedness: Optionally override handedness.
        Returns:
            List of HandLandmarks messages.
        """
        hand_landmarks_list = []
        if len(detection_results_list) != 0:
            for detection_result in detection_results_list:
                if (
                    detection_result.handedness is not None
                    and detection_result.hand_landmarks is not None
                    and detection_result.hand_world_landmarks is not None
                ):
                    hand_landmarks = HandLandmarks()
                    if handedness is not HandednessEnum.NEITHER.value:
                        hand_landmarks.handedness = handedness
                    else:
                        hand_landmarks.handedness = detection_result.handedness
                    hand_landmarks.hand_landmarks = self.hand_landmark_detection.convert_normalizedlandmarkslist_to_pose_array(
                        detection_result.hand_landmarks, image_msg.header
                    )
                    hand_landmarks.hand_world_landmarks = (
                        self.hand_landmark_detection.convert_normalizedlandmarkslist_to_pose_array(
                            detection_result.hand_world_landmarks, image_msg.header
                        )
                    )
                    hand_landmarks_list.append(hand_landmarks)
        return hand_landmarks_list



def main(args=None):
    """
    Main entry point for the gesture detection action node.
    Initializes ROS2, creates the node, and spins the executor.
    """
    rclpy.init(args=args)
    node = GestureActionNode()
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
