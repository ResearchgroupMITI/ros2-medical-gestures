import os

# ROS
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    """
    Generates LaunchDescription for tiered gesture detection and action server.
    """
    
    param_file_gesture_detection = os.path.join(
        get_package_share_directory("msr_gesture"), "params", "gesture_detection.yaml"
    )

    default_yolo_model_path = os.path.join(
        get_package_share_directory("msr_gesture"), "models", "hand_landmark_detector", "no_flip_color_med_hsv.onnx" #"hsv_130.onnx"
    )

    namespace_arg = DeclareLaunchArgument(
        'namespace',
        default_value='msr_gesture',
        description='Namespace for all nodes topic to run under'
    )

    detector_backend_arg = DeclareLaunchArgument(
        'detector_backend',
        default_value='yolo',
        description='Hand landmark detector backend: mediapipe|yolo'
    )

    yolo_model_path_arg = DeclareLaunchArgument(
        'yolo_model_path',
        default_value=default_yolo_model_path,
        description='Path to YOLO ONNX model when detector_backend is yolo'
    )

        # Declare launch arguments
    topic_image_arg = DeclareLaunchArgument(
        'topic_image',
        default_value='/camera/camera/color/image_raw',
        description='Input image topic'
    )
    publish_gesture_image_arg = DeclareLaunchArgument(
        'publish_gesture_image',
        default_value='false',
        description='Whether to publish gesture image'
    )


    namespace_config = LaunchConfiguration('namespace')
    detector_backend_config = LaunchConfiguration('detector_backend')
    yolo_model_path_config = LaunchConfiguration('yolo_model_path')
    topic_image_config = LaunchConfiguration('topic_image')
    publish_gesture_image_config = LaunchConfiguration('publish_gesture_image')



    gesture_action_server = Node(
        name="gesture_action_node",
        package="msr_gesture",
        namespace=namespace_config, 
        executable="gesture_detection_action.py", 
        emulate_tty=True,
        output={"both": {"screen", "log", "own_log"}},
        parameters=[
            param_file_gesture_detection,
            {
                'detector_backend': detector_backend_config,
                'yolo_model_path': yolo_model_path_config,
                'topic_image': topic_image_config,
                'publish_gesture_image': publish_gesture_image_config,
            },
        ],
        arguments=["--ros-args", "--log-level", "info"],
    )

    nodes_list = [
        namespace_arg,
        detector_backend_arg,
        yolo_model_path_arg,
        topic_image_arg,
        publish_gesture_image_arg,
        gesture_action_server
    ]

    return LaunchDescription(nodes_list)
