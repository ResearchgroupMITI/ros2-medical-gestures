
#!/usr/bin/env python3
"""
test_image_publisher.py
----------------------
Publishes a test image to a ROS2 image topic for gesture detection testing.
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os

class TestImagePublisher(Node):
    def __init__(self):
        super().__init__('test_image_publisher')
        
        # Using the specific topic your gesture node expects
        self.image_publisher = self.create_publisher(
            Image, 
            '/camera/camera/color/image_raw', 
            10
        )
        
        self.bridge = CvBridge()
        
        # Absolute path to your specific frame
        # Change this line in your __init__:
        self.image_path = '/robot_ws/src/msr_gesture/tests/frame0176_edited_blurr.png'
        
        # Timer to publish at 0.5Hz
        self.timer = self.create_timer(2.0, self.timer_callback)
        self.get_logger().info(f"Publishing image from: {self.image_path}")

    def timer_callback(self):
        cv_image = cv2.imread(self.image_path)
        
        if cv_image is not None:
            # Convert OpenCV matrix to ROS Image message
            image_message = self.bridge.cv2_to_imgmsg(cv_image, encoding="bgr8")
            image_message.header.frame_id = "camera_link"
            image_message.header.stamp = self.get_clock().now().to_msg()
            
            self.image_publisher.publish(image_message)
        else:
            self.get_logger().error(f"Could not read image at {self.image_path}. Check the path!")

def main(args=None):
    rclpy.init(args=args)
    node = TestImagePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
