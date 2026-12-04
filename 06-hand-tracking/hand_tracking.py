
import cv2
import time
import mediapipe as mp

from pathlib import Path
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# -----------------------------------
# 1. Load MediaPipe Model
# -----------------------------------

model_path = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "hand_landmarker.task"
)

base_options = python.BaseOptions(
    model_asset_path=str(model_path)
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)

detector = vision.HandLandmarker.create_from_options(options)


# -----------------------------------
# 2. Hand Connections
# -----------------------------------

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# -----------------------------------
# 3. Store Finger Movement
# -----------------------------------

trails = [
    deque(maxlen=50),
    deque(maxlen=50)
]


# -----------------------------------
# 4. Open Webcam
# -----------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam")
    detector.close()
    raise SystemExit

previous_time = time.time()
timestamp_ms = 0

try:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Cannot read webcam frame")
            break

        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Create MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Generate increasing video timestamp
        timestamp_ms = max(
            timestamp_ms + 1,
            time.monotonic_ns() // 1_000_000
        )

        # Detect and track hands
        results = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        # -----------------------------------
        # 5. Process Detected Hands
        # -----------------------------------

        if results.hand_landmarks:

            for hand_index, hand_landmarks in enumerate(
                results.hand_landmarks
            ):

                points = []

                # Get all 21 landmarks
                for landmark in hand_landmarks:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (0, 255, 0),
                        -1
                    )

                # Draw hand skeleton
                for start, end in connections:

                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (255, 0, 0),
                        2
                    )

                # -----------------------------------
                # 6. Track Index Finger Tip
                # -----------------------------------

                index_x, index_y = points[8]

                trails[hand_index].append(
                    (index_x, index_y)
                )

                # Highlight index fingertip
                cv2.circle(
                    frame,
                    (index_x, index_y),
                    10,
                    (0, 0, 255),
                    -1
                )

                # Display finger position
                cv2.putText(
                    frame,
                    f"Hand {hand_index + 1}: ({index_x}, {index_y})",
                    (20, 50 + hand_index * 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

        else:
            # Clear trails when no hands are detected
            for trail in trails:
                trail.clear()

        # -----------------------------------
        # 7. Draw Movement Trails
        # -----------------------------------

        for trail in trails:

            for i in range(1, len(trail)):

                cv2.line(
                    frame,
                    trail[i - 1],
                    trail[i],
                    (0, 255, 255),
                    3
                )

        # -----------------------------------
        # 8. Calculate FPS
        # -----------------------------------

        current_time = time.time()

        fps = 1 / max(
            current_time - previous_time,
            0.0001
        )

        previous_time = current_time

        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Display webcam
        cv2.imshow(
            "MediaPipe Hand Tracking",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    cap.release()
    detector.close()
    cv2.destroyAllWindows()

    print("Hand Tracking Stopped")
