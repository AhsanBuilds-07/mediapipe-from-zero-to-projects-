# Day 2 – OpenCV and Hand Detection

## 1. What is OpenCV?

OpenCV is an open-source computer vision library used to process images and videos.

## 2. What is a Video Frame?

A frame is a single image captured from a video.

For example, a webcam capturing 30 FPS processes approximately 30 frames per second.

## 3. Important OpenCV Functions

| Function | Purpose |
|---|---|
| `cv2.VideoCapture(0)` | Opens webcam |
| `cap.read()` | Reads a video frame |
| `cv2.imshow()` | Displays video |
| `cv2.waitKey()` | Waits for keyboard input |
| `cap.release()` | Releases webcam |
| `cv2.cvtColor()` | Converts image color format |

## 4. RGB vs BGR

RGB means Red, Green and Blue.

BGR means Blue, Green and Red.

OpenCV commonly uses BGR, while we convert frames to RGB before creating our MediaPipe image.

## 5. What is Hand Landmarker?

MediaPipe Hand Landmarker is a prebuilt machine learning task that detects important points on human hands.

It provides:
- 21 hand landmarks
- Normalized image coordinates
- World coordinates
- Left and right hand classification

## 6. What I Practiced

- Accessing webcam using OpenCV.
- Reading continuous video frames.
- Converting BGR images to RGB.
- Loading a MediaPipe hand model.
- Running hand detection in VIDEO mode.
- Detecting and drawing 21 hand landmarks.

