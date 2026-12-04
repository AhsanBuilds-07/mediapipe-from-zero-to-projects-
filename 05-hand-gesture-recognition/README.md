# 05 - Hand Gesture Recognition

## Overview

This project recognizes different hand gestures in real time using MediaPipe Hand Landmarker and OpenCV.

It uses the 21 hand landmarks to identify raised and folded fingers and recognize basic gestures.

## Technologies Used

- Python
- MediaPipe Tasks
- OpenCV
- NumPy
- Math

## Features

- Real-time hand detection
- Detects up to two hands
- Identifies raised and folded fingers
- Recognizes four basic hand gestures
- Displays gesture names on the webcam
- Displays finger values
- Displays FPS (Frames Per Second)
- Draws hand landmarks and connections

## Supported Gestures

| Gesture | Finger Values |
|---|---|
| Open Palm | [1, 1, 1, 1, 1] |
| Fist | [0, 0, 0, 0, 0] |
| Peace Sign | [0, 1, 1, 0, 0] |
| Thumbs Up | [1, 0, 0, 0, 0] |

Here:
- 1 = Finger is raised
- 0 = Finger is folded

The finger order is Thumb, Index, Middle, Ring and Pinky.

## How It Works

1. OpenCV captures frames from the webcam.
2. MediaPipe detects the hand and predicts 21 landmarks.
3. The program checks the landmark coordinates.
4. Finger detection logic determines which fingers are raised.
5. Gesture recognition logic matches the finger values with predefined patterns.
6. OpenCV displays the recognized gesture.

## Project Structure

```text
05-hand-gesture-recognition/
├── gesture_recognition.py
└── README.md
```

The trained model is reused from the main project's `models/` directory.

## How to Run

Activate the existing virtual environment:

```bash
cd ~/Desktop/mediapipe-from-zero-to-projects-
source .venv/bin/activate
```

Navigate to the project:

```bash
cd 05-hand-gesture-recognition
```

Run the program:

```bash
python gesture_recognition.py
```

Press `Q` to close the webcam.

## Learning Outcomes

- Understanding hand gesture recognition
- Working with MediaPipe landmarks
- Understanding coordinate-based finger detection
- Using conditional statements for gesture classification
- Calculating distances between landmarks
- Understanding real-time computer vision

## Limitations

- Gesture recognition uses basic coordinate-based rules.
- Thumb detection may not work perfectly for every hand orientation.
- Rotated hands can affect finger detection.
- More advanced gestures require improved detection logic or machine learning.

## Future Improvements

- Add more hand gestures
- Improve thumb detection
- Improve recognition for rotated hands
- Build a virtual mouse
- Build a virtual drawing application
- Control system volume using hand gestures