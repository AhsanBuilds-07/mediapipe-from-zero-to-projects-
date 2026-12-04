import cv2
import mediapipe as mp
import time
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load MediaPipe model
model_path = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=str(model_path)),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

# Open webcam
cap = cv2.VideoCapture(0)

# Drawing canvas
canvas = None
previous_point = None

# Drawing settings
mode = "DRAW"
draw_color = (0, 255, 0)
draw_thickness = 6
eraser_thickness = 45

timestamp_ms = 0

while cap.isOpened():
    success, frame = cap.read()

    if not success:
        print("Could not access webcam")
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = frame.copy()
        canvas[:] = 0

    height, width, _ = frame.shape

    # Convert frame to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = max(timestamp_ms + 1, time.monotonic_ns() // 1_000_000)

    # Detect hand
    result = detector.detect_for_video(mp_image, timestamp_ms)

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]

        # Get index finger tip and joints
        index_tip = hand[8]
        index_pip = hand[6]

        middle_tip = hand[12]
        middle_pip = hand[10]

        ring_tip = hand[16]
        ring_pip = hand[14]

        pinky_tip = hand[20]
        pinky_pip = hand[18]

        # Convert normalized coordinates to pixels
        x = int(index_tip.x * width)
        y = int(index_tip.y * height)

        # Check whether index is raised and other fingers are folded
        index_up = index_tip.y < index_pip.y
        middle_down = middle_tip.y > middle_pip.y
        ring_down = ring_tip.y > ring_pip.y
        pinky_down = pinky_tip.y > pinky_pip.y

        drawing_gesture = (
            index_up and middle_down and ring_down and pinky_down
        )

        if drawing_gesture:
            if previous_point is not None:
                if mode == "DRAW":
                    cv2.line(
                        canvas,
                        previous_point,
                        (x, y),
                        draw_color,
                        draw_thickness
                    )
                else:
                    # Erase by drawing black over the existing line
                    cv2.line(
                        canvas,
                        previous_point,
                        (x, y),
                        (0, 0, 0),
                        eraser_thickness
                    )

            previous_point = (x, y)

            # Show cursor
            cursor_size = 10 if mode == "DRAW" else eraser_thickness // 2
            cursor_color = draw_color if mode == "DRAW" else (255, 255, 255)

            cv2.circle(frame, (x, y), cursor_size, cursor_color, 2)

        else:
            previous_point = None

    else:
        previous_point = None

    # Combine camera frame and drawing canvas
    output = cv2.addWeighted(frame, 1, canvas, 1, 0)

    # Display current mode
    cv2.putText(
        output,
        f"MODE: {mode}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.putText(
        output,
        "D: Draw | E: Erase | C: Clear | Q: Quit",
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("Virtual Drawing", output)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("d"):
        mode = "DRAW"
        previous_point = None

    elif key == ord("e"):
        mode = "ERASE"
        previous_point = None

    elif key == ord("c"):
        canvas[:] = 0
        previous_point = None

    elif key == ord("q"):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()