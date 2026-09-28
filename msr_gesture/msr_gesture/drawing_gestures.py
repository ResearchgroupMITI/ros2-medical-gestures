
#!/usr/bin/env python3
"""
drawing_gestures.py
------------------
Utility class for drawing hand and human pose landmarks on images.
"""
from typing import Deque, Dict, List, Tuple
import cv2
import numpy as np


class DrawingGestures:
    """
    Utility class for drawing hand and human pose landmarks on images.
    Provides methods for drawing lines, circles, rectangles, and text overlays.
    """

    def __init__(self) -> None:
        self.hand_lines = self._get_line_for_hand_landmarks()
        self.human_pose_lines = self._get_lines_for_human_pose()
        self.hand_circles = self._get_circles_for_hand()
        self.human_pose_circles = self._get_circles_for_human_pose()

    def draw_landmarks(
        self,
        image: np.ndarray,
        landmarks: List[List[int]],
        lines: List[List[int]],
        circles: Dict[int, Tuple[int, Tuple[int, int, int], Tuple[int, int, int]]],
    ) -> np.ndarray:
        """
        Draws lines and circles for landmarks on the input image.
        Args:
            image: Input image (NumPy array).
            landmarks: List of landmark coordinates.
            lines: List of line connections.
            circles: Circle drawing parameters.
        Returns:
            Image with landmarks drawn.
        """
        if len(landmarks) > 0:
            for line in lines:
                start_point = tuple(landmarks[line[0]])
                end_point = tuple(landmarks[line[1]])
                # If the point is 3D coordinate, remove the z coordinate.
                if len(start_point) == 3:
                    start_point = (start_point[0], start_point[1])
                if len(end_point) == 3:
                    end_point = (end_point[0], end_point[1])
                image = cv2.line(image, start_point, end_point, (227, 114, 34), 2)

            for index, point in enumerate(landmarks):
                landmark_x = int(point[0])
                landmark_y = int(point[1])
                # If the point is 3D coordinate, remove the z coordinate.
                if len(point) == 3:
                    point = [point[0], point[1]]
                if index in circles:
                    radius, circle_color, border_color = circles[index]
                    image = cv2.circle(image, tuple(point), radius, circle_color, -1)
                    image = cv2.circle(image, tuple(point), radius, border_color, 2)

                cv2.putText(
                    image,
                    str(index),
                    (landmark_x + 5, landmark_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 255, 255),  # Yellow color for high visibility
                    1,
                    cv2.LINE_AA
                )

        return image


    def draw_hand_landmarks(self, image: np.ndarray, landmarks: List[List[int]]) -> np.ndarray:
        """
        Draw hand landmarks on the image.
        Args:
            image: Input image.
            landmarks: List of hand landmark coordinates.
        Returns:
            Image with hand landmarks drawn.
        """
        return self.draw_landmarks(image, landmarks, self.hand_lines, self.hand_circles)


    def draw_human_pose_landmarks(self, image: np.ndarray, landmarks: List[List[int]]) -> np.ndarray:
        """
        Draw human pose landmarks on the image.
        Args:
            image: Input image.
            landmarks: List of human pose landmark coordinates.
        Returns:
            Image with human pose landmarks drawn.
        """
        return self.draw_landmarks(image, landmarks, self.human_pose_lines, self.human_pose_circles)

    @staticmethod
    def draw_point_history(
        image: np.ndarray, point_history: Deque[List[int]], color: Tuple[int, int, int] = (0, 0, 0)
    ) -> np.ndarray:
        """
        Draw point history on image.
        Args:
            image: Input image.
            point_history: Deque of point coordinates.
            color: Color for drawing points.
        Returns:
            Image with point history drawn.
        """
        for index, point in enumerate(point_history):
            if point[0] != 0 and point[1] != 0:
                cv2.circle(image, (point[0], point[1]), 1 + int(index / 2), color, 2)
        return image

    @staticmethod
    def draw_text(
        image: np.ndarray,
        text: str,
        coordinate: Tuple[int, int],
        *,
        color: Tuple[int, int, int] = (0, 0, 0),
        font_scale: float = 0.5,
        thickness: int = 1,
    ) -> np.ndarray:
        """
        Draw text on image.
        Args:
            image: Input image.
            text: Text to draw.
            coordinate: Position for text.
            color: Text color.
            font_scale: Font scale.
            thickness: Text thickness.
        Returns:
            Image with text drawn.
        """
        if text != "":
            cv2.putText(image, text, coordinate, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
        return image

    def draw_text_with_outer_glow(
        self,
        image: np.ndarray,
        text: str,
        coordinate: Tuple[int, int],
        *,
        color_inside: Tuple[int, int, int] = (255, 255, 255),
        color_outside: Tuple[int, int, int] = (0, 0, 0),
        font_scale: float = 0.5,
        thickness: int = 1,
    ) -> np.ndarray:
        """
        Draw text with an outer glow effect on the image.
        Args:
            image: Input image.
            text: Text to draw.
            coordinate: Position for text.
            color_inside: Inner text color.
            color_outside: Outer glow color.
            font_scale: Font scale.
            thickness: Text thickness.
        Returns:
            Image with glowing text drawn.
        """
        image = self.draw_text(
            image, text, coordinate, color=color_outside, font_scale=font_scale, thickness=int(thickness * 2)
        )
        image = self.draw_text(image, text, coordinate, color=color_inside, font_scale=font_scale, thickness=thickness)
        return image

    def draw_rectangle_around_landmarks(
        self, image: np.ndarray, landmarks: List[List[int]], color: Tuple[int, int, int] = (227, 114, 34), thickness: int = 4
    ) -> np.ndarray:
        """
        Draw a rectangle around the provided landmarks, with specified thickness.
        Args:
            image: Input image.
            landmarks: List of landmark coordinates.
            color: Rectangle color.
            thickness: Rectangle thickness.
        Returns:
            Image with rectangle drawn.
        """
        bounding_rect = self._calc_bounding_rect(image, landmarks)
        cv2.rectangle(image, (bounding_rect[0], bounding_rect[1]), (bounding_rect[2], bounding_rect[3]), color, thickness)
        return image

    def draw_text_at_top_of_landmarks(
        self,
        image: np.ndarray,
        text: str,
        landmarks: List[List[int]],
        *,
        textcolor_inside: Tuple[int, int, int] = (255, 255, 255),
        textcolor_outside: Tuple[int, int, int] = (0, 0, 0),
        font_scale: float = 0.6,
    ) -> np.ndarray:
        """
        Draw text at the top of the bounding rectangle of landmarks.
        Args:
            image: Input image.
            text: Text to draw.
            landmarks: List of landmark coordinates.
            textcolor_inside: Inner text color.
            textcolor_outside: Outer text color.
            font_scale: Font scale.
        Returns:
            Image with text drawn at the top of landmarks.
        """
        bounding_rect = self._calc_bounding_rect(image, landmarks)
        if text != "":
            self.draw_text_with_outer_glow(
                image,
                text,
                (bounding_rect[0], bounding_rect[1]),
                color_inside=textcolor_inside,
                color_outside=textcolor_outside,
                font_scale=font_scale,
            )
        return image

    @staticmethod
    def _calc_bounding_rect(image: np.ndarray, landmarks: List[List[int]]) -> List[int]:
        """calculate the bounding rect of landmarks."""
        image_width, image_height = image.shape[1], image.shape[0]

        landmark_array = np.empty((0, 2), int)

        for landmark in landmarks:
            landmark_x = min(int(landmark[0]), image_width - 1)
            landmark_y = min(int(landmark[1]), image_height - 1)

            landmark_point = [np.array((landmark_x, landmark_y))]

            landmark_array = np.append(landmark_array, landmark_point, axis=0)

        x, y, width, height = cv2.boundingRect(landmark_array)

        return [x, y, x + width, y + height]

    @staticmethod
    def _get_line_for_hand_landmarks() -> List[List[int]]:
        """Defining lines for drawing hand landmarks."""
        lines = [
            # Thumb
            [2, 3],
            [3, 4],
            # Index finger
            [5, 6],
            [6, 7],
            [7, 8],
            # Middle finger
            [9, 10],
            [10, 11],
            [11, 12],
            # Ring finger
            [13, 14],
            [14, 15],
            [15, 16],
            # Little finger
            [17, 18],
            [18, 19],
            [19, 20],
            # Palm
            [0, 1],
            [1, 2],
            [2, 5],
            [5, 9],
            [9, 13],
            [13, 17],
            [17, 0],
        ]
        return lines

    @staticmethod
    def _get_circles_for_hand() -> Dict[int, Tuple[int, Tuple[int, int, int], Tuple[int, int, int]]]:
        """Defining circles for drawing hand landmarks."""
        circles = {
            0: (2, (255, 255, 255), (0, 0, 0)),
            1: (2, (255, 255, 255), (0, 0, 0)),
            2: (2, (255, 255, 255), (0, 0, 0)),
            3: (2, (255, 255, 255), (0, 0, 0)),
            4: (4, (255, 255, 255), (0, 0, 0)),
            5: (2, (255, 255, 255), (0, 0, 0)),
            6: (2, (255, 255, 255), (0, 0, 0)),
            7: (2, (255, 255, 255), (0, 0, 0)),
            8: (4, (255, 255, 255), (0, 0, 0)),
            9: (2, (255, 255, 255), (0, 0, 0)),
            10: (2, (255, 255, 255), (0, 0, 0)),
            11: (2, (255, 255, 255), (0, 0, 0)),
            12: (4, (255, 255, 255), (0, 0, 0)),
            13: (2, (255, 255, 255), (0, 0, 0)),
            14: (2, (255, 255, 255), (0, 0, 0)),
            15: (2, (255, 255, 255), (0, 0, 0)),
            16: (4, (255, 255, 255), (0, 0, 0)),
            17: (2, (255, 255, 255), (0, 0, 0)),
            18: (2, (255, 255, 255), (0, 0, 0)),
            19: (2, (255, 255, 255), (0, 0, 0)),
            20: (4, (255, 255, 255), (0, 0, 0)),
        }
        return circles

    @staticmethod
    def draw_bounding_boxes(image: np.ndarray, boxes: np.ndarray, color=(227, 114, 34), thickness=8) -> np.ndarray:
        img = image.copy()
        if boxes is None or len(boxes) == 0:
            return img
        for box in boxes:
            cx, cy, bw, bh = box
            x1 = int(cx - bw/2)
            y1 = int(cy - bh/2)
            x2 = int(cx + bw/2)
            y2 = int(cy + bh/2)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        return img

    @staticmethod
    def _get_circles_for_human_pose() -> Dict[int, Tuple[int, Tuple[int, int, int], Tuple[int, int, int]]]:
        """Defining circles for drawing human pose landmarks."""
        circles = {
            0: (2, (255, 0, 0), (0, 0, 0)),
            1: (2, (255, 0, 0), (0, 0, 0)),
            2: (2, (255, 0, 0), (0, 0, 0)),
            3: (2, (255, 0, 0), (0, 0, 0)),
            4: (2, (255, 0, 0), (0, 0, 0)),
            5: (2, (255, 0, 0), (0, 0, 0)),
            6: (2, (255, 0, 0), (0, 0, 0)),
            7: (2, (255, 0, 0), (0, 0, 0)),
            8: (2, (255, 0, 0), (0, 0, 0)),
            9: (2, (255, 0, 0), (0, 0, 0)),
            10: (2, (255, 0, 0), (0, 0, 0)),
            11: (2, (255, 0, 0), (0, 0, 0)),
            12: (2, (255, 0, 0), (0, 0, 0)),
            13: (2, (255, 0, 0), (0, 0, 0)),
            14: (2, (255, 0, 0), (0, 0, 0)),
            15: (2, (255, 0, 0), (0, 0, 0)),
            16: (2, (255, 0, 0), (0, 0, 0)),
            17: (2, (255, 0, 0), (0, 0, 0)),
            18: (2, (255, 0, 0), (0, 0, 0)),
            19: (2, (255, 0, 0), (0, 0, 0)),
            20: (2, (255, 0, 0), (0, 0, 0)),
            21: (2, (255, 0, 0), (0, 0, 0)),
            22: (2, (255, 0, 0), (0, 0, 0)),
            23: (2, (255, 0, 0), (0, 0, 0)),
            24: (2, (255, 0, 0), (0, 0, 0)),
            25: (2, (255, 0, 0), (0, 0, 0)),
            26: (2, (255, 0, 0), (0, 0, 0)),
            27: (2, (255, 0, 0), (0, 0, 0)),
            28: (2, (255, 0, 0), (0, 0, 0)),
            29: (2, (255, 0, 0), (0, 0, 0)),
            30: (2, (255, 0, 0), (0, 0, 0)),
            31: (2, (255, 0, 0), (0, 0, 0)),
            32: (2, (255, 0, 0), (0, 0, 0)),
        }
        return circles

    @staticmethod
    def _get_lines_for_human_pose() -> List[List[int]]:
        '''"""Defining lines for drawing human pose landmarks."""'''
        lines = [
            # Face
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 7],
            [0, 4],
            [4, 5],
            [5, 6],
            [6, 8],
            [9, 10],
            # Ears to shoulders
            [7, 11],
            [8, 12],
            # Arms
            [11, 13],
            [13, 15],
            [15, 17],
            [17, 19],
            [19, 15],
            [15, 21],
            [12, 14],
            [14, 16],
            [16, 18],
            [18, 20],
            [20, 16],
            [16, 22],
            # Body to legs
            [11, 12],
            [11, 33],
            [12, 33],
            [23, 33],
            [24, 33],
            [11, 23],
            [12, 24],
            [23, 24],
            # Legs
            [23, 25],
            [25, 27],
            [27, 29],
            [29, 31],
            [27, 31],
            [24, 26],
            [26, 28],
            [28, 30],
            [30, 32],
            [28, 32],
        ]
        return lines
