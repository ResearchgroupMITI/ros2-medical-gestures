import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, GroupAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node, PushRosNamespace
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    pkg_dir = get_package_share_directory("msr_gesture")
    gesture_launch_file = os.path.join(pkg_dir, "launch", "gesture_detection_node.launch.py")

    # Camera node publishes to: /camera/camera/color/image_raw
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


    # We define the mapping here.
    # The nodes expect: /camera/camera/color/image_raw
    # We leave this alone so they continue to look for the global camera topic.
    
    pipeline_a = GroupAction([
        PushRosNamespace('pipeline_mediapipe'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gesture_launch_file),
            launch_arguments={'detector_backend': 'mediapipe'}.items()
        )
    ])

    pipeline_b = GroupAction([
        PushRosNamespace('pipeline_yolo'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gesture_launch_file),
            launch_arguments={'detector_backend': 'yolo'}.items()
        )
    ])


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
        pipeline_a,
        pipeline_b,
        foxglove_bridge
    ])