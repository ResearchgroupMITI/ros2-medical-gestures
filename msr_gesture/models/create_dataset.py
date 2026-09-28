
#!/usr/bin/env python3
"""
create_dataset.py
-----------------
Creates datasets for keypoint and point history classifiers using ROS topics.
"""
import csv
import itertools
import os
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

# Thirdparty
import cv2 as cv
import rclpy
from cv_bridge import CvBridge
from cvfpscalc.cvfpscalc import CvFpsCalc
from keypoint_classifier.keypoint_classifier import KeyPointClassifier  # pylint: disable=no-name-in-module
from mediapipe.framework.formats.landmark_pb2 import NormalizedLandmarkList
from numpy.typing import NDArray
from rclpy.node import Node
from sensor_msgs.msg import Image

# ROS messages
from geometry_msgs.msg import PoseStamped

# Current package
from msr_gesture.drawing_gestures import DrawingGestures
from msr_gesture.gesture_detection_dataclass import DetectedHandLandmarks
from msr_gesture.gesture_detection_enums import HandLandmarksEnum
from msr_gesture.hand_landmarks_detection import HandLandmarksDetection

# Path logic
script_directory = Path(__file__).resolve().parent.parent / "model"
POINT_HISTORY_DIR = os.path.join(script_directory, "point_history_classifier")
KEYPOINT_DIR = os.path.join(script_directory, "keypoint_classifier/")

class CreateDataset(Node):
    """Create dataset for keypoint classifier and keypoint history classifier using ROS topics."""

    def __init__(
        self,
        history_length: int = 16,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        super().__init__('gesture_dataset_creator')

        # Parameters
        topic_image = self.declare_parameter("topic_image", "/camera/camera/color/image_raw").value

        # keypoint history classifier settings
        self.history_length = history_length
        self.point_history: Deque[List[float]] = deque(maxlen=history_length)
        self.timeseries_gesture_history: Deque[int] = deque(maxlen=history_length)

        # Load labels and models using os.path.join for safety
        self.keypoint_classifier_labels = self._load_labels(os.path.join(KEYPOINT_DIR, "labels.csv"))
        self.point_history_classifier_labels = self._load_labels(os.path.join(POINT_HISTORY_DIR, "labels.csv"))
        self.keypoint_classifier = KeyPointClassifier(model_path=os.path.join(KEYPOINT_DIR, "classifier.tflite"))

        self.cv_fps_calc = CvFpsCalc(buffer_len=10)
        self.drawing_gestures = DrawingGestures()
        self.bridge = CvBridge()
        
        self.hand_landmark_detection = HandLandmarksDetection(
            self.get_logger(),
            mediapipe_min_detection_confidence=min_detection_confidence,
            mediapipe_min_tracking_confidence=min_tracking_confidence,
            num_hands=1,
            running_mode="VIDEO",
        )

        # Subscription and state
        self.mode = "Viewer"
        self.image_sub = self.create_subscription(Image, topic_image, self.image_callback, 10)
        self.get_logger().info(f"Subscribed to {topic_image}. Window active.")

    def image_callback(self, msg: Image) -> None:
        """Callback to process images and handle keyboard input."""
        # Convert ROS Image to OpenCV (BGR)
        image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        
        # Handle keyboard events (0-9 for classes, k/h/v for modes)
        key = cv.waitKey(1) & 0xFF
        if key == 27:  # ESC
            rclpy.shutdown()
            return
        
        self.mode = self._select_mode(key, self.mode)
        class_id = self._select_class_id(key)

        # Main processing logic
        image_for_drawing = self._processing_by_mode(image, self.mode, class_id)

        cv.imshow("Create Hand Gesture Dataset", image_for_drawing)

    def _processing_by_mode(self, image: NDArray, mode: str, class_id: int) -> NDArray:
        """Estimates landmarks from the image, processes them according to the mode, and returns the image."""
        fps = self.cv_fps_calc.get()
        # image processing
        image_rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        hand_sign_label = None

        

        # detect hand landmarks
        hand_2d_landmarks_list_in_image, normalized_hand_3d_landmarks_list = self._get_hand_landmarks_detection_result(
            image_rgb
        )
        if len(hand_2d_landmarks_list_in_image) == 0 and len(normalized_hand_3d_landmarks_list) == 0:
            return image


        # processing by mode
        if mode in "keypointClassifier" and (0 <= class_id <= 9):
            self._write_data_to_csv(class_id, KEYPOINT_DIR + "dataset.csv", normalized_hand_3d_landmarks_list)
        elif mode == "Viewer":
            hand_sign_label = self._try_keypoint_classifier(normalized_hand_3d_landmarks_list)
            

        # draw
        image = self._draw_keypoint_classifier(image, "Right", hand_sign_label, hand_2d_landmarks_list_in_image)
        image = self.drawing_gestures.draw_hand_landmarks(image, hand_2d_landmarks_list_in_image)
        image = self._draw_fps_mode_key(fps, mode, class_id, image)
        return image

    def _get_hand_landmarks_detection_result(
        self,
        image: NDArray,
    ) -> Tuple[List[List[int]], List[float]]:
        """Get the hand landmarks detection result."""
        hand_2d_landmarks_list_in_image, normalized_hand_3d_landmarks_list = [], []

        
        hand_detection_results, output_image = self.hand_landmark_detection.detect_hand_landmarks_from_image(
            image
        )
        if hand_detection_results:
            (
                hand_2d_landmarks_list_in_image,
                normalized_hand_3d_landmarks_list,
            ) = self._process_hand_detection_result(
                hand_detection_results,
                output_image,
            )
        return hand_2d_landmarks_list_in_image, normalized_hand_3d_landmarks_list



    def _process_hand_detection_result(
        self,
        hand_detection_results: List[DetectedHandLandmarks],
        hand_image: NDArray,
    ) -> Tuple[List[List[int]], List[float]]:
        """Process the hand detection result and return the hand landmarks in image, normalized hand 3d landmarks, and
        normalized hand 3d landmarks with origin changed."""
        # convert to list from NormalizedLandmarkList
        hand_3d_landmarks_list = self._convert_normalizedlandmarklist_to_list(
            hand_detection_results[0].hand_world_landmarks
        )
        hand_2d_landmarks_list = self._convert_normalizedlandmarklist_to_list(hand_detection_results[0].hand_landmarks)

        # # convert to the relative coordinates based on point of the wrist from absolute coordinates
        # hand_2d_landmarks_list = self._change_origin_points(
        #     hand_2d_landmarks_list, hand_2d_landmarks_list[HandLandmarksEnum.WRIST.value]
        # )
        # convert to coordinates in the hand detected image
        hand_2d_landmarks_list_in_image = self._convert_2d_landmarks_in_image(hand_2d_landmarks_list, hand_image)
        # convert to coordinates in the image for drawing
    
        # convert to the relative coordinates based on point of the wrist
        hand_3d_landmarks_list_wrist_origin = self._change_origin_points(
            hand_3d_landmarks_list, hand_3d_landmarks_list[HandLandmarksEnum.WRIST.value]
        )
        normalized_hand_3d_landmarks_list_wrist_origin = self._convert_normalized_landmark(
            hand_3d_landmarks_list_wrist_origin
        )
        return (
            hand_2d_landmarks_list_in_image,
            normalized_hand_3d_landmarks_list_wrist_origin,
        )


    @staticmethod
    def _convert_posestamped_list(landmarks: List[List[float]]) -> List[PoseStamped]:
        """Convert to Posestamped list from landmarks list."""
        posestamped_list = []
        for landmark in landmarks:
            posestamped = PoseStamped()
            posestamped.pose.position.x = landmark[0]
            posestamped.pose.position.y = landmark[1]
            posestamped.pose.position.z = landmark[2]
            posestamped_list.append(posestamped)
        return posestamped_list

    @staticmethod
    def _convert_2d_landmarks_in_image(landmarks_list: List[List[float]], image: NDArray) -> List[List[int]]:
        """Convert to the relative coordinates in image from normalized coordinates."""
        landmarks_list_2d = []
        for landmark in landmarks_list:
            landmark_x = int(landmark[0] * image.shape[1])
            landmark_y = int(landmark[1] * image.shape[0])
            # landmark_z = landmark.z
            landmarks_list_2d.append([landmark_x, landmark_y])
        return landmarks_list_2d

    @staticmethod
    def _add_num_in_list(list_1: List[List[int]], list_2: List[int]) -> List[List[int]]:
        result_list = []
        for sublist in list_1:
            result = [num_list_1 + num_list_2 for num_list_1, num_list_2 in zip(sublist, list_2)]
            result_list.append(result)
        return result_list

    @staticmethod
    def _convert_flatten_deque_list(deque_list: Deque[List[float]]) -> List[float]:
        """Convert to flatten list from deque list."""
        return list(itertools.chain.from_iterable(list(deque_list)))


    def _try_keypoint_classifier(
        self,
        pre_processed_landmark_list: List[float],
    ) -> Optional[str]:
        """Try to execute keypoint classifier."""
        hand_sign_label = None
        try:
            # Keypoint Classifier
            hand_sign_id = self.keypoint_classifier(pre_processed_landmark_list)
            hand_sign_label = self.keypoint_classifier_labels[hand_sign_id]
        except IndexError as e:
            print(e)
            print(
                "Error: Number of classes in labels.csv and keypoint_classifier "
                "do not match.\n"
                "If you will create new dataset, you don't need to care about this error."
            )
        return hand_sign_label

    @staticmethod
    def _prepare_camera() -> cv.VideoCapture:
        cap = cv.VideoCapture(CAMERA_DEVICE)
        cap.set(cv.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH_HEIGHT[0])
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, CAMERA_WIDTH_HEIGHT[1])
        return cap

    @staticmethod
    def _load_labels(file_path: str) -> List[str]:
        """load labels from csv file."""
        with open(file_path, encoding="utf-8-sig") as file:
            labels = csv.reader(file)
            labels_list = [row[0] for row in labels]
            return labels_list

    @staticmethod
    def _select_mode(key: int, mode: str) -> str:
        key_dict = {107: "keypointClassifier", 104: "KeypointHistoryClassifier", 118: "Viewer"}
        return key_dict.get(key, mode)

    @staticmethod
    def _select_class_id(key: int) -> int:
        """Get class id from key event."""
        class_id = -1
        if 48 <= key <= 57:
            class_id = key - 48
        return class_id

    @staticmethod
    def _convert_normalizedlandmarklist_to_list(landmarks: any) -> List[List[float]]:
        landmarks_list = []
        if landmarks:
            # Add this line to access the actual list inside the LandmarkList object
            iterable = landmarks.landmark if hasattr(landmarks, 'landmark') else landmarks
            for landmark in iterable:
                landmarks_list.append([landmark.x, landmark.y, landmark.z])
        return landmarks_list

    @staticmethod
    def _change_origin_points(landmarks_list: List[List[float]], new_origin_point: List[float]) -> List[List[float]]:
        """Convert to List from NormalizedLandmarkList."""
        pre_processed_landmarks_list = []
        for landmark in landmarks_list:
            pre_processed_landmarks_list.append(
                [
                    landmark[0] - new_origin_point[0],
                    landmark[1] - new_origin_point[1],
                    landmark[2] - new_origin_point[2],
                ]
            )
        return pre_processed_landmarks_list

    @staticmethod
    def _convert_normalized_landmark(landmarks_list: List[List[float]]) -> List[float]:
        """Convert to the normalized coordinates from hand_world_landmarks."""
        normalized_landmarks_list = []
        if landmarks_list:
            # convert to flattened list
            flattened_landmarks_list = list(itertools.chain.from_iterable(landmarks_list))
            # Normalization
            max_value = max(value for value in flattened_landmarks_list)
            min_value = min(value for value in flattened_landmarks_list)
            normalized_landmarks_list = [
                (value - min_value) / (max_value - min_value) for value in flattened_landmarks_list
            ]
        return normalized_landmarks_list

    @staticmethod
    def _write_data_to_csv(class_id: int, filepath: str, data_list: List[float]) -> None:
        """write data to csv file."""
        with open(filepath, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([class_id, *data_list])

    def _draw_fps_mode_key(
        self,
        fps: float,
        mode: str,
        class_id: int,
        image_for_drawing: NDArray,
    ) -> NDArray:
        # Draw FPS
        image_for_drawing = self.drawing_gestures.draw_text_with_outer_glow(
            image_for_drawing, "FPS:" + str(fps), (10, 30), font_scale=0.5
        )
        # Draw mode
        if mode is not None:
            image_for_drawing = self.drawing_gestures.draw_text_with_outer_glow(
                image_for_drawing, "MODE: " + mode, (10, 90), font_scale=0.6
            )
        # Draw number of key
        if 0 <= class_id <= 9:
            image_for_drawing = self.drawing_gestures.draw_text_with_outer_glow(
                image_for_drawing, "NUM:" + str(class_id), (10, 110), font_scale=0.6
            )
        return image_for_drawing

    def _draw_keypoint_classifier(
        self, image: NDArray, handedness: Optional[str], hand_sign_text: Optional[str], landmarks: List[List[int]]
    ) -> NDArray:
        """Draw keypoint classifier result on image."""
        if hand_sign_text and handedness:
            self.drawing_gestures.draw_rectangle_around_landmarks(image, landmarks)
            self.drawing_gestures.draw_text_at_top_of_landmarks(image, handedness + ":" + hand_sign_text, landmarks)
        return image

    def _draw_point_history_classifier(self, image: NDArray, finger_gesture_text: Optional[str]) -> NDArray:
        """Draw point history classifier result on image."""
        if finger_gesture_text:
            self.drawing_gestures.draw_text_with_outer_glow(
                image, "Point History: " + finger_gesture_text, (10, 60), font_scale=0.6, thickness=2
            )
        return image


def main(args=None):
    rclpy.init(args=args)
    node = CreateDataset()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()