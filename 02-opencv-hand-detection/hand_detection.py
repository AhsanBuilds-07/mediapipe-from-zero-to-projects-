
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Model path
model_path = "models/hand_landmarker.task"

# Configure MediaPipe
base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

# Create hand detector
with vision.HandLandmarker.create_from_options(options) as detector:

    # Open webcam
    cap = cv2.VideoCapture(0)

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17)
    ]

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Camera not detected!")
            break

        # Mirror the camera
        frame = cv2.flip(frame, 1)

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        # Convert frame into MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Create timestamp for video frame
        timestamp = time.monotonic_ns() // 1_000_000

        # Detect hands
        result = detector.detect_for_video(
            mp_image, timestamp
        )

        height, width, _ = frame.shape

        # Check detected hands
        if result.hand_landmarks:

            for hand in result.hand_landmarks:

                points = []

                # Get landmark coordinates
                for landmark in hand:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))

                    # Draw landmark points
                    cv2.circle(
                        frame, (x, y), 5,
                        (0, 255, 0), -1
                    )

                # Draw connections
                for start, end in connections:

                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (255, 0, 0),
                        2
                    )

            cv2.putText(
                frame,
                "Hand Detected!",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

        else:
            cv2.putText(
                frame,
                "No Hand Detected",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        cv2.imshow("MediaPipe Hand Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
