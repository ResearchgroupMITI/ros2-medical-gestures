
#!/usr/bin/env python
"""
hand_landmarks_detection.py
--------------------------
Hand landmark detection utilities and adapters for MediaPipe and YOLO backends.
"""
import math
import time
from typing import Dict, List, Optional, Tuple
import cv2
from ament_index_python.packages import get_package_share_directory
import mediapipe as mp
import numpy as np
import onnxruntime as ort
import os
from pathlib import Path
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from std_msgs.msg import Header
from msr_gesture.drawing_gestures import DrawingGestures
from msr_gesture.gesture_detection_dataclass import DetectedHandLandmarks, HandNumberInHumanPose
from msr_gesture.gesture_detection_enums import HandednessEnum, PoseLandmarksEnum
mp_hands = mp.solutions.hands

# --- new: lightweight adapter stubs for YOLO / RTMPose backends ------------
class _SimpleLandmark:
    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

class _SimpleLandmarkList:
    def __init__(self, landmarks: List[_SimpleLandmark]):
        # mirror MediaPipe attribute name used elsewhere (.landmark)
        self.landmark = landmarks

class YoloOnnxAdapter:
    """Adapter that runs a YOLO-like ONNX model and returns 21 keypoints per detected hand.

    This adapter attempts to handle two common output patterns:
    - keypoint tensor with shape (N, 63) or (N, 21, 3) containing normalized x,y,(z)
    - if keypoints are not present, it falls back to generating coarse landmarks from bboxes.

    The produced keypoints are normalized [0..1] coordinates and wrapped into
    objects compatible with the rest of the pipeline (._SimpleLandmarkList).
    """
    def _logger_obj(self):
        """Return a logger instance whether logger is an object or a callable provider."""
        return self.logger() if callable(self.logger) else self.logger

    def _log(self, level: str, message: str) -> None:
        logger = self._logger_obj()
        if level == "info":
            logger.info(message)
        elif level in ("warn", "warning"):
            logger.warn(message)
        elif level == "error":
            logger.error(message)
        else:
            logger.info(message)

    def __init__(
        self,
        logger,
        num_hands: int = 1,
        model_path: Optional[str] = None,
        input_size: Tuple[int, int] = (640, 640),
        conf_threshold: float = 0.1,
        iou_threshold: float = 0.4,
    ):  # (640, 640)
        self.logger = logger
        self.num_hands = max(1, num_hands)
        self.input_wh = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        # Resolve ONNX model path
        if model_path:
            model_file = Path(model_path)
        else:
            try:
                share_dir = get_package_share_directory('msr_gesture')
                model_file = Path(share_dir) / 'models/hand_landmark_detector/100_medglove_hsv.onnx'
            except Exception:
                model_file = Path("")

        if not model_file.exists():
            self._log("error",f"Model not found at {model_file}. Shutting down session.")
            self.session = None
            rclpy.try_shutdown()
            return

        try:
            providers = ['CPUExecutionProvider']
            # prefer CUDA if available
            if 'CUDAExecutionProvider' in ort.get_available_providers():
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.session = ort.InferenceSession(str(model_file), providers=providers)
            input_meta = self.session.get_inputs()[0]
            for i, output in enumerate(self.session.get_outputs()):
                self._log("warn",f"Output {i}: Name={output.name}, Shape={output.shape}")
            self.input_name = input_meta.name

            # Prefer model-declared NCHW size when static, fallback to provided default.
            in_shape = input_meta.shape
            if (
                isinstance(in_shape, list)
                and len(in_shape) == 4
                and isinstance(in_shape[2], int)
                and isinstance(in_shape[3], int)
                and in_shape[2] > 0
                and in_shape[3] > 0
            ):
                self.input_wh = (in_shape[3], in_shape[2])

            self._log("info", f"[msr_gesture][YoloOnnxAdapter]: Loaded ONNX model {model_file} using providers={providers}")
            self._log("info", f"[msr_gesture][YoloOnnxAdapter]: Using model input size {self.input_wh[0]}x{self.input_wh[1]}")
        except Exception as e:
            self._log("error", f"[msr_gesture][YoloOnnxAdapter]: Failed to load ONNX model: {e}")
            self.session = None

    def _apply_numpy_nms(self, predictions: np.ndarray, iou_threshold: float = 0.4) -> np.ndarray:
        """filters overlapping bounding boxes using pure numpy vectorized operations."""
        raw_boxes = predictions[:, 0:4]
        confidence_scores = predictions[:, 4]

        x_min = raw_boxes[:, 0] - (raw_boxes[:, 2] / 2.0)
        y_min = raw_boxes[:, 1] - (raw_boxes[:, 3] / 2.0)
        x_max = raw_boxes[:, 0] + (raw_boxes[:, 2] / 2.0)
        y_max = raw_boxes[:, 1] + (raw_boxes[:, 3] / 2.0)

        box_areas = (x_max - x_min) * (y_max - y_min)
        sort_order = confidence_scores.argsort()[::-1]
        surviving_indices = []
        
        while sort_order.size > 0:
            current_index = sort_order[0]
            surviving_indices.append(current_index)

            intersection_x_min = np.maximum(x_min[current_index], x_min[sort_order[1:]])
            intersection_y_min = np.maximum(y_min[current_index], y_min[sort_order[1:]])
            intersection_x_max = np.minimum(x_max[current_index], x_max[sort_order[1:]])
            intersection_y_max = np.minimum(y_max[current_index], y_max[sort_order[1:]])

            intersection_width = np.maximum(0.0, intersection_x_max - intersection_x_min)
            intersection_height = np.maximum(0.0, intersection_y_max - intersection_y_min)
            intersection_area = intersection_width * intersection_height

            union_area = box_areas[current_index] + box_areas[sort_order[1:]] - intersection_area
            iou_ratios = intersection_area / union_area

            non_overlapping_indices = np.where(iou_ratios <= iou_threshold)[0]
            sort_order = sort_order[non_overlapping_indices + 1]

        return predictions[surviving_indices]

    def _preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        # image expected RGB, normalize to [0,1], resize with aspect fit and pad
        h, w = image.shape[:2]
        in_w, in_h = self.input_wh
        scale = min(in_w / w, in_h / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(image, (nw, nh))
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        dx = (in_w - nw) // 2
        dy = (in_h - nh) // 2
        canvas[dy:dy+nh, dx:dx+nw] = resized
        tensor = canvas.astype(np.float32) / 255.0
        # if model expects NCHW
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        return tensor, scale, dx, dy

    def _postprocess_keypoints(self, kps: np.ndarray, scale: float, dx: int, dy: int, orig_w: int, orig_h: int) -> List[_SimpleLandmarkList]:
        """Quick fix: always take the first detection, do not compare confidences or require valid points."""
        results = []
        if kps.ndim == 2 and kps.shape[1] == 63:
            kps = kps.reshape((-1, 21, 3))

        if kps.ndim == 3 and kps.shape[2] >= 2:
            # Only process the first detected hand
            person = kps[0]
            landmarks = []
            for (x, y, *rest) in person:
                keypoint_confidence = float(rest[0]) if rest else 0.0
                x = float(x)
                y = float(y)
                if abs(x) <= 1.5 and abs(y) <= 1.5:
                    canvas_x = x * self.input_wh[0]
                    canvas_y = y * self.input_wh[1]
                else:
                    canvas_x = x
                    canvas_y = y
                img_x = (canvas_x - dx) / scale
                img_y = (canvas_y - dy) / scale
                norm_x = min(max(img_x / float(orig_w), 0.0), 1.0)
                norm_y = min(max(img_y / float(orig_h), 0.0), 1.0)
                landmarks.append(_SimpleLandmark(norm_x, norm_y, keypoint_confidence))
            results.append(_SimpleLandmarkList(landmarks))
        return results

    def detect(self, image: np.ndarray) -> List[DetectedHandLandmarks]:
            if self.session is None:
                return []

            h, w = image.shape[:2]
            # 1. Preprocess: Resize and normalize (Keep this lightweight)
            input_tensor, scale, dx, dy = self._preprocess(image)
            
            try:
                # 2. Single Inference Call
                # Direct index [0] to get 'output0'
                out = self.session.run(None, {self.input_name: input_tensor})
                predictions = out[0] # Shape: (1, 300, 69)
                
                # Squeeze batch dimension: (300, 69)
                predictions = predictions[0] 
            except Exception as e:
                self._log("error", f"YOLO Inference failed: {e}")
                return []

            # 3. Early Exit Masking (The biggest CPU saver)
            # Only keep rows where confidence (index 4) > threshold
            conf_mask = predictions[:, 4] > self.conf_threshold
            valid_data = predictions[conf_mask]

            if valid_data.shape[0] == 0:
                return []

            # 4. NMS (Only if you have overlapping boxes)
            # Since valid_data is now very small (1-5 rows), this is nearly instant
            filtered = self._apply_numpy_nms(valid_data, iou_threshold=self.iou_threshold)
            
            # 5. Direct Keypoint Slicing
            # Extract the last 63 columns and reshape to (N, 21, 3)
            # Using .copy() ensures memory is contiguous for the next step
            target_count = min(len(filtered), self.num_hands)
            kp_array = filtered[:target_count, -63:].reshape(-1, 21, 3).copy()

            # 6. Postprocess and Handedness
            landmark_lists = self._postprocess_keypoints(kp_array, scale, dx, dy, w, h)
            
            detections = []
            for ll in landmark_lists:
                det = DetectedHandLandmarks()
                # Vectorized check for left/right
                det.handedness = self._determine_handedness(ll.landmark)
                
                if det.handedness == HandednessEnum.LEFT.value:
                    ll.landmark = self._remap_to_left_hand(ll.landmark)
                    
                det.hand_landmarks = ll
                det.hand_world_landmarks = _SimpleLandmarkList([])
                detections.append(det)

            return detections


    def _remap_to_left_hand(self, landmarks: List[_SimpleLandmark]) -> List[_SimpleLandmark]:
        """
        reorders landmarks using the dataset's flip_index to correct the 
        visual finger mapping for left hands.
        """
        # specific flip_idx from your training yaml
        flip_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
     
        # reorder landmark list based on the mapping
        return [landmarks[i] for i in flip_index]

    def _determine_handedness(self, landmarks: List[_SimpleLandmark]) -> int:
        """
        Heuristic to determine handedness based on palm orientation.
        Uses Wrist (0), Index MCP (5), and Pinky MCP (17).
        """
        # Vector from Wrist to Index MCP
        v1 = np.array([landmarks[5].x - landmarks[0].x, landmarks[5].y - landmarks[0].y])
        # Vector from Wrist to Pinky MCP
        v2 = np.array([landmarks[17].x - landmarks[0].x, landmarks[17].y - landmarks[0].y])
        
        # Cross product (2D)
        cross_product = v1[0] * v2[1] - v1[1] * v2[0]
        
        if cross_product > 0:
            #self._log("info", f"Left {HandednessEnum.LEFT.value}")
            return HandednessEnum.LEFT.value
            
        else:
            #self._log("info", f"Right {HandednessEnum.RIGHT.value}")
            return HandednessEnum.RIGHT.value


    def reinit(self, model_path: Optional[str] = None):
        # allow reloading model
        if model_path:
            try:
                providers = ['CPUExecutionProvider']
                if 'CUDAExecutionProvider' in ort.get_available_providers():
                    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
                self.session = ort.InferenceSession(str(model_path), providers=providers)
                self.input_name = self.session.get_inputs()[0].name
                self._log("info", f"[msr_gesture][YoloOnnxAdapter]: reloaded ONNX model {model_path}")
            except Exception as e:
                self._log("error", f"[msr_gesture][YoloOnnxAdapter]: failed to reload: {e}")


class HandLandmarksDetection:
    def __init__(
        self,
        logger,
        mediapipe_min_detection_confidence: float = 0.4,
        mediapipe_min_tracking_confidence: float = 0.4,
        yolo_conf_threshold: float = 0.4,
        yolo_iou_threshold: float = 0.4,
        num_hands: int = 1,
        running_mode: str = "IMAGE",
        backend: str = "mediapipe",
        yolo_model_path: Optional[str] = None,
    ) -> None:
        # Backend selection: mediapipe (default), yolo
        self.backend = (backend or "mediapipe").lower()
        self.running_mode = running_mode
        self.drawing_gestures = DrawingGestures()
        self.get_logger = lambda: logger  # Store the logger reference
        self.last_success_mode = "NONE"
        self.num_hands = max(1, num_hands)
        mp_min_detection = float(mediapipe_min_detection_confidence)
        mp_min_tracking = float(mediapipe_min_tracking_confidence)
        yolo_min_conf = float(yolo_conf_threshold)

        if self.backend == "mediapipe":
            # Use MediaPipe hands as before
            self.landmarker = mp_hands.Hands(
                static_image_mode=(running_mode == "IMAGE"),
                max_num_hands=self.num_hands,
                min_detection_confidence=mp_min_detection,
                min_tracking_confidence=mp_min_tracking,
            )
            self._use_mediapipe = True
            self.get_logger().info("[msr_gesture]: Using backend=mediapipe")
        elif self.backend == "yolo":
            # Initialize YOLO ONNX adapter using provided model path (or package default)
            self.adapter = YoloOnnxAdapter(
                self.get_logger(),
                num_hands=self.num_hands,
                model_path=yolo_model_path,
                conf_threshold=yolo_min_conf,
                iou_threshold=yolo_iou_threshold,
            )
            self._use_mediapipe = False
            self.get_logger().info("[msr_gesture]: Using backend=yolo")
        else:
            # unknown backend -> fall back to mediapipe
            self.get_logger().warn(f"[msr_gesture]: Unknown backend '{backend}', falling back to mediapipe")
            self.landmarker = mp_hands.Hands(
                static_image_mode=(running_mode == "IMAGE"),
                max_num_hands=self.num_hands,
                min_detection_confidence=mp_min_detection,
                min_tracking_confidence=mp_min_tracking,
            )
            self._use_mediapipe = True

    def detect_hand_landmarks_from_image(self, image: np.ndarray) -> Tuple[List[DetectedHandLandmarks], np.ndarray]:
        """
        Simplified inference: Bypasses domain bias augmentation.
        """
        if not self._use_mediapipe:
            try:
                detected_landmarks = self.adapter.detect(image)
                return detected_landmarks, image
            except Exception as e:
                self.get_logger().error(f"[msr_gesture]: Adapter detection failed: {e}")
                return [], image

        img_to_proc = image.copy()
        img_to_proc.flags.writeable = False
        
        results = self.landmarker.process(img_to_proc)

        detected_landmarks = self.format_hand_landmarks(results)
        return detected_landmarks, image


    def old_detect_hand_landmarks_from_image(self, image: np.ndarray) -> Tuple[List[DetectedHandLandmarks], np.ndarray]:
        """
        Inference with strategy penalization to prevent 'choppy' color-mode jumping.
        """
        # Non-MediaPipe backends run through lightweight adapters directly.
        if not self._use_mediapipe:
            try:
                detected_landmarks = self.adapter.detect(image)
                return detected_landmarks, image
            except Exception as e:
                self.get_logger().error(f"[msr_gesture]: Adapter detection failed: {e}")
                return [], image

        best_results = None
        best_score = 0.0
        winning_mode = "NONE"

        # Define search modes
        search_modes = ['original', 'white', 'blue', 'green']
        
        # 1. Tiered Evaluation
        for mode in search_modes:
            # Skip/Process based on mode
            if mode == 'original':
                img_to_proc = image.copy()
            else:
                img_to_proc = self._apply_domain_bias(image, mode=mode)
            
            img_to_proc.flags.writeable = False
            results = self.landmarker.process(img_to_proc)

            if results.multi_hand_landmarks:
                # MediaPipe legacy doesn't always expose raw palm scores easily in the top-level 
                # result, so we use 'Landmark Consistency' or 'Presence' as a proxy.
                # If your version doesn't have score, we use a 'Stickiness' bias:
                
                current_score = 1.0 # Base score for finding a hand
                
                # Penalize if this mode is NOT what worked last frame
                if mode.upper() != self.last_success_mode:
                    current_score -= 0.3 # The 'Penalty'
                
                if current_score > best_score:
                    best_score = current_score
                    best_results = results
                    winning_mode = mode.upper()
                    
                    # Optimization: If the 'Correct' mode finds it, stop early
                    if winning_mode == self.last_success_mode:
                        break

        # 2. Update State and Log
        if winning_mode != self.last_success_mode:
            self.get_logger().info(f"Strategy Switched: {self.last_success_mode} -> {winning_mode}")
            self.last_success_mode = winning_mode
   
        detected_landmarks = self.format_hand_landmarks(best_results)
        return detected_landmarks, image


    def _apply_domain_bias(self, image: np.ndarray, mode: str) -> np.ndarray:
        """
        Specialized color remapping based on the glove color domain.
        """
        ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
        y_channel, cr_channel, cb_channel = cv2.split(ycrcb)
        
        # Target skin-cluster constants
        target_cr, target_cb = 145, 115

        if mode == 'white':
            # Target White: Lift Cr and suppress Cb slightly for neutral bright areas
            _, mask = cv2.threshold(y_channel, 180, 255, cv2.THRESH_BINARY)
            # Narrower blur for 'crisp' white edges
            relevance = cv2.boxFilter(mask, -1, (3, 3)).astype(np.float32) / 255.0



        elif mode == 'green':
     
            # Target Green: Simplified threshold matching the 'blue' pattern
            _, mask = cv2.threshold(cr_channel, 110, 255, cv2.THRESH_BINARY_INV)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            relevance = cv2.boxFilter(mask, -1, (3, 3)).astype(np.float32) / 255.0
            target_cr, target_cb = 155, 110

        elif mode == 'blue':
            # Target Blue/Green: Look for 'Cold' Cr values
            _, mask = cv2.threshold(cr_channel, 120, 255, cv2.THRESH_BINARY_INV)
            # Morphological opening to keep finger shapes solid
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
            relevance = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32) / 255.0

        # Apply the Lerp (Linear Interpolation)
        adapted_cr = ((1.0 - relevance) * cr_channel + (relevance * target_cr)).astype(np.uint8)
        adapted_cb = ((1.0 - relevance) * cb_channel + (relevance * target_cb)).astype(np.uint8)

        # Contrast: Use a lighter touch to prevent 'choppy' edge artifacts
        clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
        y_final = clahe.apply(y_channel)

        merged = cv2.merge([y_final, adapted_cr, adapted_cb])
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2RGB)

    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Applies CLAHE to make hand/glove boundaries sharper."""
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_channel, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l_channel)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

    def format_hand_landmarks(self, results) -> List[DetectedHandLandmarks]:
        """Standardizes the output regardless of detection method."""
        if results is None or not hasattr(results, 'multi_hand_landmarks') or not results.multi_hand_landmarks:
            return []
        detected_hand_landmarks_list = []
        if results.multi_hand_landmarks and results.multi_handedness:
            for i, handedness in enumerate(results.multi_handedness):
                detection = DetectedHandLandmarks()
                label = handedness.classification[0].label
                
                detection.handedness = (
                    HandednessEnum.RIGHT.value if label == "Right" 
                    else HandednessEnum.LEFT.value
                )
                
                detection.hand_landmarks = results.multi_hand_landmarks[i]
                detection.hand_world_landmarks = results.multi_hand_world_landmarks[i]
                detected_hand_landmarks_list.append(detection)
                
        return detected_hand_landmarks_list


    @staticmethod
    def convert_normalizedlandmarkslist_to_pose_array(landmarks, header: Header) -> PoseArray:
        """
        Convert landmarks to PoseArray. 
        Note: Removed 'NormalizedLandmark' type hint to prevent NameError.
        """
        pose_array = PoseArray()
        pose_array.header = header
        
        # In legacy, 'landmarks' is a LandmarkList object containing .landmark array
        for landmark in landmarks.landmark:
            pose = Pose()
            pose.position.x = landmark.x
            pose.position.y = landmark.y
            pose.position.z = landmark.z
            pose_array.poses.append(pose)
        return pose_array

    @staticmethod
    def convert_pose_array_to_landmark_list_in_image(hand_landmarks: PoseArray, image: np.ndarray) -> List[List[int]]:
        """Convert to List from PoseArray."""
        landmarks_list = []
        if hand_landmarks:
            for pose in hand_landmarks.poses:
                point_x = int((pose.position.x) * image.shape[1])
                point_y = int((pose.position.y) * image.shape[0])
                landmarks_list.append([point_x, point_y])
        return landmarks_list


    
    def _determine_handedness(self, landmarks: List[_SimpleLandmark]) -> int:
        """
        Heuristic to determine handedness based on palm orientation.
        Uses Wrist (0), Index MCP (5), and Pinky MCP (17).
        """
        # Vector from Wrist to Index MCP
        v1 = np.array([landmarks[5].x - landmarks[0].x, landmarks[5].y - landmarks[0].y])
        # Vector from Wrist to Pinky MCP
        v2 = np.array([landmarks[17].x - landmarks[0].x, landmarks[17].y - landmarks[0].y])
        
        # Cross product (2D)
        cross_product = v1[0] * v2[1] - v1[1] * v2[0]
        
        # This logic assumes the palm is facing the camera. 
        # You may need to flip the logic depending on your model's training data.
        if cross_product > 0:
            #self._log("info", f"Left {HandednessEnum.LEFT.value}")
            return HandednessEnum.LEFT.value
            
        else:
            #self._log("info", f"Right {HandednessEnum.RIGHT.value}")
            return HandednessEnum.RIGHT.value


    @staticmethod
    def get_hand_number_in_human_pose() -> Dict[int, HandNumberInHumanPose]:
        """Get hand points in human pose."""
        left_hand = HandNumberInHumanPose(
            wrist=PoseLandmarksEnum.LEFT_WRIST.value,
            index=PoseLandmarksEnum.LEFT_INDEX.value,
            thumb=PoseLandmarksEnum.LEFT_THUMB.value,
            pinky=PoseLandmarksEnum.LEFT_PINKY.value,
        )
        right_hand = HandNumberInHumanPose(
            wrist=PoseLandmarksEnum.RIGHT_WRIST.value,
            index=PoseLandmarksEnum.RIGHT_INDEX.value,
            thumb=PoseLandmarksEnum.RIGHT_THUMB.value,
            pinky=PoseLandmarksEnum.RIGHT_PINKY.value,
        )
        return {
            HandednessEnum.RIGHT.value: right_hand,
            HandednessEnum.LEFT.value: left_hand,
        }

    @staticmethod
    def get_cropped_image(
        pose_landmarks_list: List[PoseStamped], hand_number: HandNumberInHumanPose, image: np.ndarray
    ) -> Optional[np.ndarray]:
        """Get a cropped image based on the hand landmarks."""
        wrist_point = [
            int(pose_landmarks_list[hand_number.wrist].pose.position.x * image.shape[1]),
            int(pose_landmarks_list[hand_number.wrist].pose.position.y * image.shape[0]),
        ]
        index_point = [
            int(pose_landmarks_list[hand_number.index].pose.position.x * image.shape[1]),
            int(pose_landmarks_list[hand_number.index].pose.position.y * image.shape[0]),
        ]
        thumb_point = [
            int(pose_landmarks_list[hand_number.thumb].pose.position.x * image.shape[1]),
            int(pose_landmarks_list[hand_number.thumb].pose.position.y * image.shape[0]),
        ]
        pinky_point = [
            int(pose_landmarks_list[hand_number.pinky].pose.position.x * image.shape[1]),
            int(pose_landmarks_list[hand_number.pinky].pose.position.y * image.shape[0]),
        ]
        dist_wrist_index = math.dist(wrist_point, index_point)
        dist_thumb_pinky = math.dist(thumb_point, pinky_point)
        dist_wrist_thumb = math.dist(wrist_point, thumb_point)
        
        radius = int(max(dist_wrist_index, dist_thumb_pinky, dist_wrist_thumb) * 3.0)

        x_coords = [max(0, index_point[0] - radius), min(index_point[0] + radius, image.shape[1] - 1)]
        y_coords = [max(0, index_point[1] - radius), min(index_point[1] + radius, image.shape[0] - 1)]
        
        if radius > 0 and x_coords[1] - x_coords[0] > 0 and y_coords[1] - y_coords[0] > 0:
            return image[y_coords[0] : y_coords[1], x_coords[0] : x_coords[1]]
        return None

    @staticmethod
    def get_concatenated_image(images: List[np.ndarray]) -> np.ndarray:
        """Concatenate two images horizontally."""
        h0, w0 = images[0].shape[:2]
        h1, w1 = images[1].shape[:2]
        res = np.zeros((max(h0, h1), w0 + w1, 3), np.uint8)
        res[:h0, :w0, :3] = images[0]
        res[:h1, w0 : w0 + w1, :3] = images[1]
        return res
