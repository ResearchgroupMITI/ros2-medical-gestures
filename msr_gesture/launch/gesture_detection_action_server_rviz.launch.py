import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    # Arguments
    video_device_arg = DeclareLaunchArgument(
        'video_device',
        default_value='/dev/video0',
        description='Video device path for v4l2_camera'
    )
    
    # Camera node
    camera_node = Node(
        package='v4l2_camera',
        executable='v4l2_camera_node',
        name='v4l2_camera_node',
        parameters=[{'video_device': LaunchConfiguration('video_device')}],
        remappings=[('image_raw', '/camera/camera/color/image_raw')],
        output='screen',
    )

    # Gesture detection action launch include
    gesture_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('msr_gesture'),
                'launch',
                'gesture_detection_action_server.launch.py'
            )
        ),
        launch_arguments={
            'publish_gesture_image': 'true',
            'topic_image': '/camera/camera/color/image_raw',
        }.items(),
    )

    # RViz node
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', os.path.join(get_package_share_directory('msr_gesture'), 'rviz', 'debug_config.rviz')],
        output='screen',
    )

    return LaunchDescription([
        video_device_arg,
        camera_node,
        gesture_launch,
        rviz_node
    ])
