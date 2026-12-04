# 07 - Virtual Drawing & Volume Control

## Overview

This project combines virtual drawing and system volume control using hand gestures.

It uses MediaPipe Hand Landmarker to detect hand landmarks and OpenCV to process webcam frames in real time.

Users can draw on a virtual canvas using their index finger and control Ubuntu system volume using the distance between their thumb and index finger.

## Technologies Used

- Python
- MediaPipe Tasks
- OpenCV
- NumPy
- Math
- Subprocess
- Ubuntu pactl

## Features

### Virtual Drawing
- Draw using the index finger.
- Detect drawing gestures.
- Display continuous drawing on the screen.
- Clear the drawing canvas.

### Volume Control
- Control Ubuntu system volume using hand gestures.
- Calculate distance between thumb and index finger.
- Convert finger distance into volume percentage.
- Display current volume percentage.

### Additional Features
- Real-time hand detection.
- 21 hand landmarks.
- Hand skeleton visualization.
- FPS display.
- Keyboard controls.

## Hand Gestures

| Gesture | Action |
|---|---|
| Index finger raised, other three fingers folded | Virtual Drawing |
| Index, middle, ring and pinky folded | Volume Control |

## How It Works

1. OpenCV captures webcam frames.
2. MediaPipe detects the hand and identifies 21 landmarks.
3. The program checks the position of the fingers.
4. If the drawing gesture is detected, the index fingertip is used to draw.
5. If the volume gesture is detected, the distance between the thumb and index finger is calculated.
6. The distance is converted into a volume percentage.
7. The `pactl` command updates the Ubuntu system volume.

## Project Structure

```text
07-virtual-drawing-volume-control/
├── main.py
└── README.md
```

The trained model is reused from the main project's `models/` directory.

## Installation

Activate the existing virtual environment:

```bash
cd ~/Desktop/mediapipe-from-zero-to-projects-
source .venv/bin/activate
```

Install Python dependencies:

```bash
pip install mediapipe opencv-python numpy
```

Install Ubuntu volume control utility:

```bash
sudo apt install pulseaudio-utils
```

## How to Run

Navigate to the project:

```bash
cd 07-virtual-drawing-volume-control
```

Run the application:

```bash
python main.py
```

## Keyboard Controls

| Key | Action |
|---|---|
| Q | Exit application |
| C | Clear drawing canvas |

## Learning Outcomes

- Understanding hand gesture detection
- Working with MediaPipe landmarks
- Calculating distances between landmarks
- Implementing virtual drawing
- Understanding coordinate-based gesture recognition
- Controlling system volume through Python
- Using OpenCV for real-time applications
- Integrating multiple computer vision features

## Limitations

- Gesture recognition uses coordinate-based rules.
- Hand orientation can affect finger detection.
- Volume mapping may need calibration for different users.
- System volume control requires a working PulseAudio-compatible `pactl` interface.

