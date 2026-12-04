# 04 - Hand Landmark Detection

## Overview
This project detects a human hand using MediaPipe Hand Landmarker and identifies 21 important landmarks on the hand in real time using a webcam.

It uses OpenCV to display the webcam feed and draw circles, lines, and landmark IDs.

## Technologies Used
- Python
- MediaPipe Tasks
- OpenCV
- NumPy

## Features
- Real-time hand detection
- Detects up to two hands
- Identifies all 21 hand landmarks
- Displays landmark IDs (0–20)
- Draws connections between hand landmarks
- Displays hand skeleton using OpenCV

## Understanding Hand Landmarks

MediaPipe identifies 21 landmarks on each hand.

| Landmark ID | Description |
|---|---|
| 0 | Wrist |
| 1–4 | Thumb |
| 5–8 | Index Finger |
| 9–12 | Middle Finger |
| 13–16 | Ring Finger |
| 17–20 | Pinky Finger |

Each landmark contains three coordinates:

- X: Horizontal position
- Y: Vertical position
- Z: Depth position

X and Y coordinates are normalized between 0 and 1.

## Project Structure

```text
04-hand-landmark-detection/
├── landmark_detection.py
└── README.md
```

The trained model is stored in the main project's `models/` directory.

## How to Run

Activate the existing virtual environment from the main project directory:

```bash
source .venv/bin/activate
```

Navigate to the project:

```bash
cd 04-hand-landmark-detection
```

Run the program:

```bash
python landmark_detection.py
```

Press `Q` to close the webcam.

## Learning Outcomes

- Understanding MediaPipe hand landmarks
- Working with normalized coordinates
- Converting normalized coordinates into pixel coordinates
- Drawing hand landmarks using OpenCV
- Understanding real-time video processing

## Future Improvements

- Hand gesture recognition
- Finger movement tracking
- Virtual mouse control
- Virtual drawing application