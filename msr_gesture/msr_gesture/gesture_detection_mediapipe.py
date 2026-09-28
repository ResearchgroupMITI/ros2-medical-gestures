#!/usr/bin/env python3
"""
gesture_detection_mediapipe.py
------------------------------
Performs gesture recognition using the MediaPipe library.
"""
import csv
from typing import List, Tuple
from ament_index_python.packages import get_package_share_directory
import mediapipe as mp
from keypoint_classifier.keypoint_classifier import KeyPointClassifier  # pylint: disable=no-name-in-module
import numpy as np
from msr_gesture_msgs.msg import HandLandmarksDetectionResult
from msr_gesture.gesture_detection_dataclass import DetectionResult, Gesture
from msr_gesture.gesture_detection_enums import GestureEnum


class MediaPipeGestureDetection:
    """A class for performing gesture recognition using the MediaPipe library.

    This class is based on the following resources:
    - Mediapipe's gesture recognition:
        https://developers.google.com/mediapipe/solutions/vision/gesture_recognizer
    - Hand Gesture Recognition using Mediapipe:
        https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe

    Args:
        min_detection_confidence (float):
            Minimum confidence value [0.0, 1.0] for hand detection to be considered successful.
        min_tracking_confidence (float):
            Minimum confidence value [0.0, 1.0] for hand tracking to be considered successful.
        publish_gesture_image (bool):
            Whether to publish gesture images.

    Model params:
        static_image_mode(bool):
            True: static image mode, False: video mode
        max_num_hands (int):
            Maximum number of hands to detect.
        min_detection_confidence (float):
            Minimum confidence value [0.0, 1.0] for hand detection to be considered successful.
        min_tracking_confidence (float):
            Minimum confidence value [0.0, 1.0] for hand tracking to be considered successful.
        model_complexity: (int):
            Complexity of the hand landmark detection model.
            The value of 1 indicates a medium-complexity model.
            Higher values can be used for more complex models,
            while lower values can be used for simpler models.
    """

    # pylint: disable=too-few-public-methods
    # We will inherit this class in the future

    def __init__(
        self,
    ) -> None:
        # Load hand landmark detection model
        # self.hand_landmarks_detection = HandLandmarksDetection()

        # Load hand sign classifier and labels
        self.package_path = get_package_share_directory("msr_gesture")
        model_path_keypoint = f"{self.package_path}/models/keypoint_classifier/classifier.tflite"
        self._keypoint_classifier_labels = self._get_classifier_labels()
        self._keypoint_classifier = KeyPointClassifier(model_path=model_path_keypoint)
        # self.drawing_gestures = DrawingGestures()

    def detect_gesture(self, hand_result: HandLandmarksDetectionResult) -> DetectionResult:
        """Detect gestures in the given image.

        Args:
            hand_result: Hand Landmark detection result

        Returns:
            DetectionResult:
                An object containing the detected gestures 
        """
        # Get the gesture detection results
        detection_result = self._get_classification_result(hand_result)
        return detection_result

    def _get_classification_result(self, hand_result) -> DetectionResult:
        detection_result = DetectionResult()
        
        for hand in hand_result.hand_landmarks_list:
            # YOLO adapter may not provide world landmarks; fallback to image-space landmarks.
            hand_landmarks = hand.hand_world_landmarks if hand.hand_world_landmarks.poses else hand.hand_landmarks
            detection_result.gestures.append(self._classify_hand_sign(hand_landmarks))

        return detection_result

    def _classify_hand_sign(
        self, handlandmarks
    ) -> Tuple[Gesture, np.ndarray]:
        """Classify gestures by feeding the detected landmarks to the trained model."""
        gesture = Gesture()

        if handlandmarks is None or not hasattr(handlandmarks, "poses") or len(handlandmarks.poses) == 0:
            return gesture

        # Preparing the input for the model
        pre_processed_landmark_list = []
        for pose in handlandmarks.poses:
            position = pose.position
            pre_processed_landmark_list.append(position.x)
            pre_processed_landmark_list.append(position.y)
            pre_processed_landmark_list.append(position.z)

        if len(pre_processed_landmark_list) < 3:
            return gesture

        # Use wrist as a base point
        x, y, z = pre_processed_landmark_list[0], pre_processed_landmark_list[1], pre_processed_landmark_list[2]
        for i in range(len(pre_processed_landmark_list)):
            if i % 3 == 0:
                pre_processed_landmark_list[i] -= x
            elif i % 3 == 1:
                pre_processed_landmark_list[i] -= y
            elif i % 3 == 2:
                pre_processed_landmark_list[i] -= z

        # Normalizing
        max_value = max(value for value in pre_processed_landmark_list)
        min_value = min(value for value in pre_processed_landmark_list)
        if max_value == min_value:
            return gesture
        normalized_landmarks_list = [
            (value - min_value) / (max_value - min_value) for value in pre_processed_landmark_list
        ]
        

        # Hand sign classification
        hand_sign_id = self._keypoint_classifier(normalized_landmarks_list)

        # Preparing result
        gesture = Gesture(
            GestureEnum[self._keypoint_classifier_labels[hand_sign_id]].value,
        )
        return gesture

    def _get_classifier_labels(self) -> Tuple[List[str], List[str]]:
        """Read CSV to get the labels for the classifier."""
        with open(
            f"{self.package_path}/models/keypoint_classifier/labels.csv",
            encoding="utf-8-sig",
        ) as label:
            keypoint_classifier_labels = csv.reader(label)
            keypoint_classifier_labels_list = [row[0] for row in keypoint_classifier_labels]

        return keypoint_classifier_labels_list

