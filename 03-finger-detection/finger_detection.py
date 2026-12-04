from pathlib import Path
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==================================
# 1. RESOLVE MODEL PATH & LOAD MODEL
# ==================================

# Resolve path relative to this script so it works from any working directory:
# project_root/models/hand_landmarker.task
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Hand landmarker model not found at: {MODEL_PATH}"
    )

# The raw webcam frame passed to MediaPipe is NOT horizontally mirrored.
# Only the preview window (`display_frame`) is flipped for natural viewing.
INPUT_FRAME_IS_MIRRORED = False

base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

detector = vision.HandLandmarker.create_from_options(options)


# ==================================
# 2. FINGER DETECTION HELPERS
# ==================================

FINGER_TIP_AND_PIP_IDS = [
    (8, 6),    # Index finger
    (12, 10),  # Middle finger
    (16, 14),  # Ring finger
    (20, 18),  # Pinky finger
]


def is_finger_up(landmarks, tip_id, pip_id):
    """Return True when a finger tip is higher (smaller y) than its PIP joint."""
    return landmarks[tip_id].y < landmarks[pip_id].y


def is_thumb_up(landmarks):
    """Return True when the thumb is extended outward from the palm.

    Comparing `index_mcp.x` and `pinky_mcp.x` determines which side of the hand
    the thumb sits on in the current frame coordinates. For example, in an
    unmirrored frame with palm facing the camera:
      - Physical Right hand: index_mcp.x > pinky_mcp.x -> extended thumb has tip.x > ip.x
      - Physical Left hand:  index_mcp.x < pinky_mcp.x -> extended thumb has tip.x < ip.x
    Using these palm landmarks handles both hands and both palm/back-facing poses.
    """
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    index_mcp = landmarks[5]
    pinky_mcp = landmarks[17]

    if index_mcp.x > pinky_mcp.x:
        return thumb_tip.x > thumb_ip.x

    return thumb_tip.x < thumb_ip.x


# ==================================
# 3. HANDEDNESS CLASSIFICATION
# ==================================

def get_hand_label(raw_label, is_mirrored=INPUT_FRAME_IS_MIRRORED):
    """Map MediaPipe Tasks HandLandmarker output to the user's physical hand.

    Unlike legacy `mp.solutions.hands` (which assumed mirrored selfie input),
    the MediaPipe Tasks `HandLandmarker` expects an unmirrored image and
    returns the subject's physical hand directly ("Right" or "Left").
    Passing a horizontally mirrored image inverts those labels, so we only
    swap when `is_mirrored` is True.
    """
    if is_mirrored:
        if raw_label == "Right":
            return "Left"
        if raw_label == "Left":
            return "Right"

    return raw_label


# ==================================
# 4. MAIN APPLICATION LOOP
# ==================================

def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Cannot open webcam")
        detector.close()
        return

    start_time = time.monotonic()
    last_timestamp_ms = -1
    last_debug_log_time = 0.0

    try:
        while cap.isOpened():
            success, frame = cap.read()

            if not success:
                print("Cannot read webcam frame")
                break

            # Pass the original unmirrored frame to MediaPipe so handedness
            # matches the subject's physical Left / Right hands directly.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )

            # VIDEO mode requires strictly increasing integer millisecond timestamps.
            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            result = detector.detect_for_video(mp_image, timestamp_ms)

            # Mirror only the displayed preview frame; keep MediaPipe input unmirrored.
            display_frame = cv2.flip(frame, 1)
            h, w, _ = display_frame.shape

            total_fingers = 0
            now = time.monotonic()
            should_log_debug = (now - last_debug_log_time) >= 0.5
            debug_lines = []

            if result.hand_landmarks:
                for hand_index, landmarks in enumerate(result.hand_landmarks):
                    if hand_index < len(result.handedness) and result.handedness[hand_index]:
                        hand_category = result.handedness[hand_index][0]
                        raw_label = hand_category.category_name
                        confidence = hand_category.score
                    else:
                        raw_label = "Unknown"
                        confidence = 0.0

                    handedness = get_hand_label(raw_label)

                    # Count thumb + four fingers independently for this hand.
                    finger_count = 0
                    if is_thumb_up(landmarks):
                        finger_count += 1

                    for tip_id, pip_id in FINGER_TIP_AND_PIP_IDS:
                        if is_finger_up(landmarks, tip_id, pip_id):
                            finger_count += 1

                    total_fingers += finger_count

                    if should_log_debug:
                        debug_lines.append(
                            f"Hand {hand_index + 1}: "
                            f"Raw MP={raw_label} ({confidence:.2f}) -> "
                            f"Physical={handedness} Hand | "
                            f"Fingers={finger_count}/5"
                        )

                    # Draw landmarks onto the horizontally mirrored display frame.
                    for point in landmarks:
                        x = int((1.0 - point.x) * w)
                        y = int(point.y * h)
                        cv2.circle(display_frame, (x, y), 5, (0, 255, 0), -1)

                    # Draw physical hand label, finger count, and raw debug info near wrist.
                    wrist = landmarks[0]
                    label_x = max(10, min(w - 240, int((1.0 - wrist.x) * w) - 80))
                    label_y = max(35, int(wrist.y * h) - 25)

                    cv2.putText(
                        display_frame,
                        f"{handedness} Hand: {finger_count}/5",
                        (label_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 0, 0),
                        2,
                    )

                    cv2.putText(
                        display_frame,
                        f"Raw MP: {raw_label} ({confidence:.2f})",
                        (label_x, min(h - 15, label_y + 24)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 255),
                        1,
                    )

                if should_log_debug and debug_lines:
                    print(" | ".join(debug_lines))
                    last_debug_log_time = now

            # Display combined finger count out of 10.
            cv2.putText(
                display_frame,
                f"Total Fingers: {total_fingers}/10",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                3,
            )

            cv2.imshow("MediaPipe Hand Detection", display_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()
        print("Finger detection stopped successfully!")


if __name__ == "__main__":
    main()
