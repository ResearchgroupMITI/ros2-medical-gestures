cmake_minimum_required(VERSION 3.8)
project(msr_gesture)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
# uncomment the following section in order to fill in
# further dependencies manually.
# find_package(<dependency> REQUIRED)

install(DIRECTORY
  msr_gesture
  models
  tests
  launch
  params
  DESTINATION share/${PROJECT_NAME}/
)


### Python support ###
find_package(ament_cmake_python REQUIRED)
find_package(rclpy REQUIRED)

# Install Python modules
ament_python_install_package(${PROJECT_NAME})
# Install Python executables
install(PROGRAMS
  msr_gesture/gesture_detection_enums.py
  msr_gesture/drawing_gestures.py
  msr_gesture/gesture_detection_node.py
  msr_gesture/gesture_detection_action.py
  msr_gesture/hand_landmarks_detection_node.py
  models/create_dataset.py
  models/train_classifier.py
  tests/test_image_publisher.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
    find_package(ament_cmake_pytest REQUIRED)
    ament_add_pytest_test(${PROJECT_NAME}_test_gesture_detection .)
endif()

ament_package()
