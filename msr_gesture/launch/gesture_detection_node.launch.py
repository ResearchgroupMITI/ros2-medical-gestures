import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    """Generates a configurable LaunchDescription for gesture detection."""
    
    package_name = "msr_gesture"
    param_file_path = os.path.join(
        get_package_share_directory(package_name), "params", "gesture_detection.yaml"
    )
    default_yolo_model_path = os.path.join(
        get_package_share_directory("msr_gesture"), "models", "hand_landmark_detector", "no_flip_color_med_hsv.onnx" #"hsv_130.onnx"
    )

    # 1. Declare Arguments
    detector_backend_arg = DeclareLaunchArgument(
        'detector_backend',
        default_value='yolo',
        description='Detector backend: mediapipe | yolo'
    )
    
    yolo_model_path_arg = DeclareLaunchArgument(
        'yolo_model_path',
        default_value=default_yolo_model_path,
        description='Path to YOLO model file'
    )

    # 2. Define Launch Configurations
    detector_backend = LaunchConfiguration('detector_backend')
    yolo_model_path = LaunchConfiguration('yolo_model_path')

    # 3. Define Nodes
    # Parameters are a list: YAML file first, followed by manual overrides
    node_params = [
        param_file_path,
        {
            'detector_backend': detector_backend,
            'yolo_model_path': yolo_model_path,
        }
    ]

    hand_landmarks_detection = Node(
        name="hand_landmarks_detection_node",
        package=package_name,
        executable="hand_landmarks_detection_node.py",
        emulate_tty=True,
        output="screen",
        parameters=node_params,
        arguments=["--ros-args", "--log-level", "info"],
    )

    gesture_detection = Node(
        name="gesture_detection_node",
        package=package_name,
        executable="gesture_detection_node.py",
        emulate_tty=True,
        output="screen",
        parameters=node_params,
        arguments=["--ros-args", "--log-level", "info"],
    )

    return LaunchDescription([
        detector_backend_arg,
        yolo_model_path_arg,
        hand_landmarks_detection,
        gesture_detection
    ])