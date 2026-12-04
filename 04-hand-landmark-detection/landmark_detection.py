
import cv2
import time
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load MediaPipe model
model_path = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=str(model_path)
)

# Configure Hand Landmarker
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)

# Create detector
detector = vision.HandLandmarker.create_from_options(options)

# Hand connections
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# Open webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        print("Cannot access webcam")
        break

    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Convert frame into MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Detect hands in video
    timestamp_ms = time.monotonic_ns() // 1_000_000

    results = detector.detect_for_video(
        mp_image,
        timestamp_ms
    )

    # Process detected hands
    if results.hand_landmarks:

        for hand_landmarks in results.hand_landmarks:

            points = []

            # Get all 21 landmarks
            for landmark_id, landmark in enumerate(hand_landmarks):

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

                # Draw landmark point
                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

                # Display landmark ID
                cv2.putText(
                    frame,
                    str(landmark_id),
                    (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1
                )

            # Connect landmarks
            for start, end in connections:

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (255, 0, 0),
                    2
                )

    # Display webcam
    cv2.imshow("Hand Landmark Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
detector.close()
cv2.destroyAllWindows()
