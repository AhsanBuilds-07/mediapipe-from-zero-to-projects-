
import cv2
import time
import math
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# --------------------------------
# 1. Load MediaPipe Model
# --------------------------------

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


# --------------------------------
# 2. Hand Connections
# --------------------------------

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# --------------------------------
# 3. Calculate Distance
# --------------------------------

def calculate_distance(point1, point2):

    return math.hypot(
        point1.x - point2.x,
        point1.y - point2.y
    )


# --------------------------------
# 4. Detect Raised Fingers
# --------------------------------

def detect_fingers(hand_landmarks):

    fingers = []

    # Thumb detection using distance
    thumb_tip = hand_landmarks[4]
    thumb_ip = hand_landmarks[3]
    index_mcp = hand_landmarks[5]

    tip_distance = calculate_distance(
        thumb_tip, index_mcp
    )

    ip_distance = calculate_distance(
        thumb_ip, index_mcp
    )

    if tip_distance > ip_distance * 1.15:
        fingers.append(1)
    else:
        fingers.append(0)

    # Index, Middle, Ring and Pinky
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    for tip, pip in zip(finger_tips, finger_pips):

        if hand_landmarks[tip].y < hand_landmarks[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


# --------------------------------
# 5. Recognize Hand Gesture
# --------------------------------

def recognize_gesture(fingers):

    if fingers == [1, 1, 1, 1, 1]:
        return "Open Palm"

    elif fingers == [0, 0, 0, 0, 0]:
        return "Fist"

    elif fingers == [0, 1, 1, 0, 0]:
        return "Peace Sign"

    elif fingers == [1, 0, 0, 0, 0]:
        return "Thumbs Up"

    else:
        return "Unknown Gesture"


# --------------------------------
# 6. Open Webcam
# --------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam")
    detector.close()
    raise SystemExit

previous_time = time.time()

try:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Cannot read webcam frame")
            break

        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = time.monotonic_ns() // 1_000_000

        results = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        # --------------------------------
        # 7. Process Detected Hands
        # --------------------------------

        if results.hand_landmarks:

            for hand_landmarks in results.hand_landmarks:

                # Draw landmark points
                points = []

                for landmark in hand_landmarks:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 0),
                        -1
                    )

                # Draw hand connections
                for start, end in connections:

                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (255, 0, 0),
                        2
                    )

                # Detect fingers
                fingers = detect_fingers(hand_landmarks)

                # Recognize gesture
                gesture = recognize_gesture(fingers)

                # Display gesture
                cv2.putText(
                    frame,
                    gesture,
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                # Display finger values
                cv2.putText(
                    frame,
                    f"Fingers: {fingers}",
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

        else:

            cv2.putText(
                frame,
                "No Hand Detected",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        # --------------------------------
        # 8. Calculate FPS
        # --------------------------------

        current_time = time.time()

        fps = 1 / max(current_time - previous_time, 0.0001)

        previous_time = current_time

        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "MediaPipe Gesture Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    cap.release()
    detector.close()
    cv2.destroyAllWindows()

    print("Gesture Recognition Stopped")
