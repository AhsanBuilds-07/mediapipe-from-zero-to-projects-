# Day 1 – Introduction to MediaPipe 🚀

## 1. What is MediaPipe?

MediaPipe is an open-source framework developed by Google for building applications involving computer vision, machine learning and real-time perception.

In simple words, MediaPipe helps computers understand visual information captured through a camera.

## 2. Why do we use MediaPipe?

MediaPipe provides ready-to-use machine learning solutions for different tasks.

Some examples:

- Hand Landmarker
- Face Landmarker
- Pose Landmarker
- Gesture Recognizer
- Object Detector

## 3. How does MediaPipe work?

A typical computer vision application follows these steps:

1. Input: Capture an image or video.
2. Processing: Send the input to a MediaPipe task.
3. Detection: The model analyzes the input.
4. Output: Receive structured detection results.
5. Application logic: Use the results to perform an action.

## 4. MediaPipe vs OpenCV

| OpenCV | MediaPipe |
|---|---|
| Captures images and videos | Provides prebuilt ML tasks |
| Processes images | Detects landmarks and objects |
| Handles webcam input | Analyzes visual information |
| Displays video | Returns detection results |

Both libraries can be used together.

## 5. Important Terminology

- Model: A trained machine learning system.
- Detection: Finding an object in an image.
- Landmark: An important point on an object.
- Tracking: Following an object across video frames.
- Inference: Running a trained model on new input.

## 6. Installation

```bash
python -m pip install mediapipe opencv-python
```

## 7. First Python Example

```python
import mediapipe as mp
import cv2

print("MediaPipe:", mp.__version__)
print("OpenCV:", cv2.__version__)

print("Welcome to MediaPipe Learning!")
```

## 8. Real-World Applications

1. Hand gesture recognition
2. Virtual mouse control
3. Fitness posture monitoring
4. Face filters
5. Sign language recognition experiments

## 9. What I Learned Today

- Understood what MediaPipe is.
- Learned why MediaPipe is useful.
- Understood the difference between MediaPipe and OpenCV.
- Learned important computer vision terminology.
- Installed MediaPipe and OpenCV.
- Executed my first Python program using MediaPipe.
