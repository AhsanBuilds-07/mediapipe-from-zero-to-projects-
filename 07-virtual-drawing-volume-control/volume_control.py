import cv2
import mediapipe as mp
import numpy as np
import math
import time
import shutil
import subprocess
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Check whether pactl is installed
pactl_available = shutil.which("pactl") is not None

# Load MediaPipe model
model_path = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=str(model_path)),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

timestamp_ms = 0
last_volume = -1


def set_volume(volume):
    global last_volume

    if not pactl_available:
        return

    volume = int(np.clip(volume, 0, 100))

    # Avoid repeatedly sending the same volume
    if last_volume == -1 or abs(volume - last_volume) >= 2:
        try:
            subprocess.run(
                ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{volume}%"],
                check=True,
                capture_output=True,
                text=True
            )
            last_volume = volume
        except subprocess.CalledProcessError:
            print("Could not change system volume. Check your audio server.")


while cap.isOpened():
    success, frame = cap.read()

    if not success:
        print("Could not access webcam")
        break

    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = max(timestamp_ms + 1, time.monotonic_ns() // 1_000_000)

    result = detector.detect_for_video(mp_image, timestamp_ms)

    volume = 0
    volume_detected = False

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]

        # Thumb tip and index finger tip
        thumb = hand[4]
        index = hand[8]

        # Middle, ring and pinky fingers
        middle_down = hand[12].y > hand[10].y
        ring_down = hand[16].y > hand[14].y
        pinky_down = hand[20].y > hand[18].y

        # Require the other three fingers to be folded
        if middle_down and ring_down and pinky_down:

            thumb_x = int(thumb.x * width)
            thumb_y = int(thumb.y * height)

            index_x = int(index.x * width)
            index_y = int(index.y * height)

            # Distance between thumb and index finger
            distance = math.hypot(
                index_x - thumb_x,
                index_y - thumb_y
            )

            # Use palm size to make the measurement more consistent
            wrist = hand[0]
            middle_mcp = hand[9]

            palm_size = math.hypot(
                (middle_mcp.x - wrist.x) * width,
                (middle_mcp.y - wrist.y) * height
            )

            if palm_size > 0:
                ratio = distance / palm_size

                # Convert finger distance into volume percentage
                volume = np.interp(ratio, [0.15, 1.0], [0, 100])
                volume = int(np.clip(volume, 0, 100))

                volume_detected = True
                set_volume(volume)

                # Draw line between thumb and index finger
                cv2.line(
                    frame,
                    (thumb_x, thumb_y),
                    (index_x, index_y),
                    (0, 255, 0),
                    3
                )

                cv2.circle(frame, (thumb_x, thumb_y), 8, (255, 0, 0), -1)
                cv2.circle(frame, (index_x, index_y), 8, (255, 0, 0), -1)

    if volume_detected:
        cv2.putText(
            frame,
            f"Volume: {volume}%",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )
    else:
        cv2.putText(
            frame,
            "Fold middle, ring and pinky fingers",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

    if not pactl_available:
        cv2.putText(
            frame,
            "pactl not installed",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    cv2.putText(
        frame,
        "Q: Quit",
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("Virtual Volume Control", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()