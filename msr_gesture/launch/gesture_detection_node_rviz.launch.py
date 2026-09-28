import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    """Generates the main LaunchDescription including camera, gesture pipeline, and visualization."""
    
    # Path to the gesture launch file you created previously
    gesture_launch_file = os.path.join(
        get_package_share_directory("msr_gesture"), "launch", "gesture_detection_node.launch.py"
    )

    # 1. Arguments
    video_device_arg = DeclareLaunchArgument(
        'video_device',
        default_value='/dev/video0',
        description='Video device path for v4l2_camera'
    )

    # 2. Camera node
    camera_node = Node(
        package='v4l2_camera',
        executable='v4l2_camera_node',
        name='v4l2_camera_node',
        parameters=[{'video_device': LaunchConfiguration('video_device')}],
        remappings=[('image_raw', '/camera/camera/color/image_raw')],
        output='screen',
    )

    # 3. Include the gesture pipeline (combining landmarks and classification)
    gesture_pipeline = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gesture_launch_file)
    )


    # RViz node (using a default or debug config if available)
    rviz_config_path = os.path.join(
        get_package_share_directory("msr_gesture"),
        "rviz",
        "debug_config.rviz"
    )
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_config_path],
        output="screen",
    )

    return LaunchDescription([
        video_device_arg,
        camera_node,
        gesture_launch,
        gesture_detection,
        rviz_node
    ])
