# MediaPipe: From Zero to Projects

Hands-on computer vision projects and progressive learning notes built with **Python**, **Google MediaPipe Tasks**, and **OpenCV** — starting from foundational concepts and building toward real-time perception applications.

---

## Tech Stack

- **Language:** Python 3
- **Computer Vision & ML:** MediaPipe (`mediapipe.tasks.python.vision`), OpenCV (`cv2`)

---

## Repository Structure

```text
mediapipe-from-zero-to-projects-/
├── 01-introduction/
│   ├── README.md                  # Day 1 notes: MediaPipe architecture, terminology & OpenCV comparison
│   └── what_is_mediapipe.py       # Environment & library version check
├── 02-opencv-hand-detection/
│   ├── README.md                  # Day 2 notes: video frames, BGR/RGB conversion & Hand Landmarker
│   ├── webcam.py                  # Real-time OpenCV webcam capture starter
│   └── hand_detection.py          # Real-time 21-point dual-hand landmark detection (VIDEO mode)
└── models/
    └── hand_landmarker.task       # Local model file (excluded via .gitignore)
```

---

## Modules Completed

| Day | Module | Key Concepts & Implementation |
|---|---|---|
| 01 | [Introduction to MediaPipe](./01-introduction/README.md) | MediaPipe vs. OpenCV pipeline, core CV/ML terminology, environment setup |
| 02 | [OpenCV & Hand Detection](./02-opencv-hand-detection/README.md) | Live webcam capture (`cv2.VideoCapture`), BGR-to-RGB conversion, mirrored feed, real-time `HandLandmarker` (`RunningMode.VIDEO`, `num_hands=2`), rendering 21 landmarks and skeleton connections |

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/AhsanBuilds-07/mediapipe-from-zero-to-projects-.git
cd mediapipe-from-zero-to-projects-
```

### 2. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install mediapipe opencv-python
```

### 3. Add the Hand Landmarker model (for Day 2)

Model binaries (`models/*.task`) are excluded from version control in `.gitignore`. Download MediaPipe's `hand_landmarker.task` bundle from the [Google AI Edge Hand Landmarker guide](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) and place it at:

```text
models/hand_landmarker.task
```

### 4. Run the scripts (from the repository root)

```bash
# Day 1: Verify MediaPipe and OpenCV installation
python 01-introduction/what_is_mediapipe.py

# Day 2: Test webcam feed
python 02-opencv-hand-detection/webcam.py

# Day 2: Run real-time hand landmark detection (press 'q' to quit)
python 02-opencv-hand-detection/hand_detection.py
```
