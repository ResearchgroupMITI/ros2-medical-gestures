
"""
gesture_detection_enums.py
-------------------------
Enumerations for gestures, commands, handedness, and directions.
"""
from enum import IntEnum

class GestureEnum(IntEnum):
    """Enumerations of available gestures that can be detected."""
    OPEN = 1
    CLOSE = 2
    POINTER = 3
    THUMBS = 4
    NOTHING = 5


class CommandEnum(IntEnum):
    """Enumerations of available actions to call."""

    STOP = 1
    COME_HERE = 2
    GO_THERE = 3
    ACTIVATE = 6
    NOTHING = 7


class HandednessEnum(IntEnum):
    """Enumerations of Handedness."""

    RIGHT = 1
    LEFT = 2
    NEITHER = 3


class HandDirectionEnum(IntEnum):
    """Enumerations of available hand directions."""

    UP = 1
    RIGHT = 2
    DOWN = 3
    LEFT = 4
    NOTHING = 5


class TimeSeriesGestureEnum(IntEnum):
    """Enumerations of available time series gestures."""

    WAVE = 0
    NOTHING = 1


class HandLandmarksEnum(IntEnum):
    """Enumerations of number of hand landmarks."""

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_FINGER_MCP = 5
    INDEX_FINGER_PIP = 6
    INDEX_FINGER_DIP = 7
    INDEX_FINGER_TIP = 8
    MIDDLE_FINGER_MCP = 9
    MIDDLE_FINGER_PIP = 10
    MIDDLE_FINGER_DIP = 11
    MIDDLE_FINGER_TIP = 12
    RING_FINGER_MCP = 13
    RING_FINGER_PIP = 14
    RING_FINGER_DIP = 15
    RING_FINGER_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


class PoseLandmarksEnum(IntEnum):
    """Enumerations of number of pose landmarks."""

    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32
    HIP_POINT = 33
