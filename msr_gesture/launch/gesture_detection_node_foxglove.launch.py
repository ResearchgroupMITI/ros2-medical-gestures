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

    # 4. Foxglove Bridge for visualization
    foxglove_bridge = Node(
        package='foxglove_bridge',
        executable='foxglove_bridge',
        name='foxglove_bridge',
        output='screen',
        parameters=[{
            'port': 8765,
            'address': '0.0.0.0',
        }]
    )

    return LaunchDescription([
        video_device_arg,
        camera_node,
        gesture_pipeline,
        foxglove_bridge
    ])