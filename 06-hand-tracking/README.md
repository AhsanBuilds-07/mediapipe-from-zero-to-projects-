# 06 - Real-Time Hand Tracking

## Overview

This project tracks human hand movements in real time using MediaPipe Hand Landmarker and OpenCV.

It detects hand landmarks and continuously follows the index fingertip to visualize hand movement.

## Technologies Used

- Python
- MediaPipe Tasks
- OpenCV
- NumPy
- Collections (deque)

## Features

- Real-time hand detection
- Tracks up to two hands
- Identifies 21 hand landmarks
- Tracks index fingertip movement
- Displays fingertip coordinates
- Draws movement trails
- Displays FPS (Frames Per Second)

## How It Works

1. OpenCV captures video from the webcam.
2. MediaPipe processes each video frame.
3. The Hand Landmarker detects hands and predicts 21 landmarks.
4. The program extracts landmark number 8 (index fingertip).
5. Fingertip coordinates are stored using a deque.
6. OpenCV connects previous and current positions to display movement trails.
7. The program continuously updates the tracking information.

## Understanding Tracking Coordinates

MediaPipe provides normalized coordinates between 0 and 1.

The program converts these coordinates into pixel positions using the webcam frame width and height.

For example:

```python
x = int(landmark.x * width)
y = int(landmark.y * height)
```

## Project Structure

```text
06-hand-tracking/
├── hand_tracking.py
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
cd 06-hand-tracking
```

Run the program:

```bash
python hand_tracking.py
```

Press `Q` to exit.

## Learning Outcomes

- Understanding real-time hand tracking
- Working with video frames
- Understanding landmark coordinates
- Tracking fingertip movement
- Using deque to store previous positions
- Drawing movement trails with OpenCV
- Understanding FPS calculation

## Limitations

- The movement trail is based on index fingertip coordinates.
- Hand tracking may become unstable if the hand is temporarily lost.
- Hand ordering can change when multiple hands are detected.
- Tracking accuracy depends on lighting, camera quality and hand visibility.

## Future Improvements

- Add hand movement direction detection.
- Track individual finger movements.
- Build a virtual mouse.
- Create a virtual drawing application.
- Control system volume using hand gestures.