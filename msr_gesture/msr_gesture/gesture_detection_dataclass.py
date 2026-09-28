
"""
gesture_detection_dataclass.py
-----------------------------
Dataclasses for gesture detection results and hand landmarks.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Any
from msr_gesture.gesture_detection_enums import GestureEnum, HandednessEnum


@dataclass
class Gesture:
    """Class for each gesture."""

    gesture: Optional[int] = GestureEnum.NOTHING.value
    handedness: Optional[int] = HandednessEnum.NEITHER.value


@dataclass
class DetectionResult:
    """Class for keeping the result organized."""

    gestures: List[Gesture] = field(default_factory=list)
    image: Optional[np.ndarray] = None


@dataclass
class DetectedHandLandmarks:
    """Class for keeping the detected landmarks organized."""

    handedness: Optional[int] = None
    # Use a generic type here to avoid hard dependency on mediapipe's
    # NormalizedLandmarkList at import time. Callers that require the concrete
    # type can cast or validate at runtime.
    hand_landmarks: Optional[Any] = None
    hand_world_landmarks: Optional[Any] = None


@dataclass
class HandNumberInHumanPose:
    """Hand number in human pose."""

    wrist: int
    index: int
    thumb: int
    pinky: int
