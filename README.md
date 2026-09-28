
# MSR Gesture

**Maintainer:** sonja.stabenow@tum.de

## Overview
![Image](images/visual_abstract.png) 

MSR Gesture is a modular ROS 2 package for real-time hand gesture detection using hand landmark detection and landmark classification. It is designed for robust deployment on both standard x86_64 and NVIDIA Jetson (ARM) platforms, supporting both static and dynamic gesture classification.

**Key Features:**
- **Hand Landmark Detection Node:** Detects 2D/3D hand landmarks from camera images using MediaPipe or YOLO backends.
- **Gesture Classifier Node:** Classifies hand gestures from detected landmarks using classification models.
- **Action Server:** Combines detection and classification, exposing a ROS 2 action interface for task-specific gesture retrieval.
- **Custom ROS 2 Messages/Actions:** For seamless integration and extensibility.
- **Docker Support:** Ready-to-use containers for both x86_64 and Jetson.

**Architecture:**

![Image](images/architecture.png) 

```
Camera/Image Topic
    │
    ▼
[Hand Landmark Detection Node]
    │
    ▼
[Gesture Classifier Node]
    │
    ▼
[Gesture Detection Action Server]  
```

- The **Hand Landmark Detection Node** subscribes to an image topic and publishes detected hand landmarks.
- The **Gesture Classifier Node** subscribes to hand landmark results and publishes recognized gestures.
- The **Action Server** provides a unified interface for requesting gesture recognition tasks, combining both detection and classification.

This modular design allows you to use the nodes independently or together, and to extend or swap out models as needed.


## Project Structure

```
msr-gesture/
├── msr_gesture/         # Main ROS2 package (nodes, models, launch, params)
├── msr_gesture_msgs/    # Custom ROS 2 messages and actions
├── docker/              # Dockerfiles and compose files
└── README.md
```

See inside each folder for details on models, scripts, and configuration files.


## Docker Usage

**Standard (x86_64):**
```bash
cd docker
docker compose build
docker compose up -d
```
Uses `Dockerfile.txt` and `docker-compose.yaml` for desktop/server.

**Jetson (NVIDIA GPU/ARM):**
```bash
cd docker
docker compose -f docker-compose-jetson-gpu.yaml build
docker compose -f docker-compose-jetson-gpu.yaml up -d
```
Uses `Dockerfile_jetson.txt` and `docker-compose-jetson-gpu.yaml` for Jetson devices.


## Building the Packages

```bash
colcon build --packages-select msr_gesture msr_gesture_msgs --symlink-install
```

## Launching Gesture Detection
```bash
ros2 launch realsense2_camera rs_launch.py
```

```bash
ros2 launch msr_gesture gesture_detection_action.launch.py
```

To send an action goal:
```bash
ros2 action send_goal /msr_gesture/get_hand_gesture msr_gesture_msgs/action/GetHandGesture "{mode: 3}"
ros2 action send_goal /msr_gesture/get_hand_gesture msr_gesture_msgs/action/GetHandGesture "{mode: 2, target_gestures: ['THUMBS', 'OPEN']}"
```

## Recording and Training New Gestures

**Record new data/classes:**
```bash
ros2 run msr_gesture create_dataset.py
```
Switch to Recording Mode: Press the "k" key. The "MODE" text in the window should change to keypointClassifier.
Select a Class: Press a number key (0-9) for the gesture you are making (e.g., 0 for "Open Palm").

Save Data: While holding the gesture and pressing the number key, the script will append the current hand coordinates to `models/keypoint_classifier/dataset.csv`.

**Verify:** 
Verify: Switch to "Viewer" mode by pressing "v" to see if the classifier recognizes your gestures using the existing model.

**Edit Gestures:** Change the list in `msr_gesture/msr_gesture/gesture_detection_enums.py`.



```python
class GestureEnum(IntEnum):
    """Enumerations of available gestures that can be detected."""
    OPEN = 1
    CLOSE = 2
    POINTER = 3
    THUMBS = 4
    NOTHING = 5
```


**Train:**
```bash
cd msr_gesture/models
python3 train_classifier.py keypoint
```

## Launching Gesture Detection

![Image](images/test_setup.png) 

```bash
ros2 launch msr_gesture gesture_detection_action.launch.py
```

Send an action goal:
```bash
ros2 action send_goal /msr_gesture/get_hand_gesture msr_gesture_msgs/action/GetHandGesture "{mode: 3}"
ros2 action send_goal /msr_gesture/get_hand_gesture msr_gesture_msgs/action/GetHandGesture "{mode: 2, target_gestures: ['THUMBS', 'OPEN']}"
```


## Configuration

Parameters for nodes are stored in YAML files under `msr_gesture/params/` (e.g., `gesture_detection.yaml`).
Override these as needed in your own workspace.

## Testing

**Test image publisher:**
```bash
python3 src/msr_gesture/msr_gesture/test_image_publisher.py
```
**Or use a laptop camera:**
```bash
ros2 run v4l2_camera v4l2_camera_node --ros-args -p video_device:="/dev/video0" --remap image_raw:=/camera/camera/color/image_raw
```

## Additional Notes

- Launch files are in Python for flexibility; parameters are always loaded from YAML.
- Custom messages and actions are defined in the `msr_gesture_msgs` package.
- For message/service/action API details, see the `msr_gesture_msgs/msg` and `msr_gesture_msgs/action` folders.

## Acknowledgements & Licensing
This project is open-sourced under the [Apache License 2.0](LICENSE).
This project builds upon concepts and components from [hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe) by Kazuhito Takahashi, which is licensed under the Apache License 2.0.

## Dataset MedGlove26
The Dataset to enrich training data with gloved images is available under [Dataset](/dataset/medglove26.zip) and may be used to retrain new datasets.
![Image](images/Dataset.png) 

## Citation

If you use this software or dataset in your research or academic work, please cite it as follows ([Citation](/LICENSE/CITATION.cff)):

Sonja Stabenow, Lukas Bernhard, Klaus Bengler, & Dirk Wilhelm. (2026). Real-Time Gesture Recognition for Medical Human-Robot Interaction. Proc. IEEE International Conference on Robot and Human Interactive Communication (RO-MAN).
