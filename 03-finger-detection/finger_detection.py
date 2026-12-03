
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==================================
# 1. LOAD MEDIAPIPE MODEL
# ==================================

base_options = python.BaseOptions(
    model_asset_path="models/hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

detector = vision.HandLandmarker.create_from_options(options)


# ==================================
# 2. FINGER DETECTION
# ==================================

def is_finger_up(landmarks, tip_id, pip_id):

    return landmarks[tip_id].y < landmarks[pip_id].y


# ==================================
# 3. THUMB DETECTION
# ==================================

def is_thumb_up(landmarks, handedness):

    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]

    if handedness == "Right":
        return thumb_tip.x < thumb_ip.x

    else:
        return thumb_tip.x > thumb_ip.x


# ==================================
# 4. GET CORRECT HAND LABEL
# ==================================

def get_hand_label(raw_label):

    # Input frame is NOT mirrored.
    # MediaPipe assumes mirrored selfie input.
    # Therefore, swap the labels.

    if raw_label == "Right":
        return "Left"

    return "Right"


# ==================================
# 5. OPEN WEBCAM
# ==================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot open webcam")
    detector.close()
    exit()

start_time = time.monotonic()


# ==================================
# 6. MAIN LOOP
# ==================================

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        print("Cannot read webcam frame")
        break

    # Original frame for MediaPipe
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp = int(
        (time.monotonic() - start_time) * 1000
    )

    result = detector.detect_for_video(
        mp_image,
        timestamp
    )

    # Mirror only for display
    display_frame = cv2.flip(frame, 1)

    h, w, _ = display_frame.shape

    total_fingers = 0

    # ==================================
    # 7. PROCESS DETECTED HANDS
    # ==================================

    if result.hand_landmarks:

        for hand_index, landmarks in enumerate(
            result.hand_landmarks
        ):

            # Get original MediaPipe classification
            raw_label = (
                result.handedness[hand_index][0].category_name
            )

            # Correct the handedness
            handedness = get_hand_label(raw_label)

            finger_count = 0

            # ==================================
            # 8. THUMB
            # ==================================

            if is_thumb_up(landmarks, handedness):
                finger_count += 1

            # ==================================
            # 9. FOUR OTHER FINGERS
            # ==================================

            fingers = [
                (8, 6),
                (12, 10),
                (16, 14),
                (20, 18)
            ]

            for tip_id, pip_id in fingers:

                if is_finger_up(
                    landmarks,
                    tip_id,
                    pip_id
                ):
                    finger_count += 1

            total_fingers += finger_count

            # ==================================
            # 10. DRAW LANDMARKS
            # ==================================

            for point in landmarks:

                x = int((1 - point.x) * w)
                y = int(point.y * h)

                cv2.circle(
                    display_frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            # ==================================
            # 11. DISPLAY LABEL NEAR EACH HAND
            # ==================================

            wrist = landmarks[0]

            label_x = int((1 - wrist.x) * w)
            label_y = int(wrist.y * h) - 25

            cv2.putText(
                display_frame,
                f"{handedness} Hand: {finger_count}/5",
                (max(10, label_x - 80), max(30, label_y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

    # ==================================
    # 12. TOTAL FINGER COUNT
    # ==================================

    cv2.putText(
        display_frame,
        f"Total Fingers: {total_fingers}/10",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        3
    )

    # ==================================
    # 13. SHOW WEBCAM
    # ==================================

    cv2.imshow(
        "MediaPipe Hand Detection",
        display_frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ==================================
# 14. RELEASE RESOURCES
# ==================================

cap.release()
detector.close()
cv2.destroyAllWindows()

print("Finger detection stopped successfully!")





























# import cv2
# import mediapipe as mp
# import time

# from mediapipe.tasks import python
# from mediapipe.tasks.python import vision


# # ==================================
# # 1. LOAD MEDIAPIPE MODEL
# # ==================================

# base_options = python.BaseOptions(
#     model_asset_path="models/hand_landmarker.task"
# )

# options = vision.HandLandmarkerOptions(
#     base_options=base_options,
#     running_mode=vision.RunningMode.VIDEO,
#     num_hands=2
# )

# detector = vision.HandLandmarker.create_from_options(options)


# # ==================================
# # 2. FINGER DETECTION
# # ==================================

# def is_finger_up(landmarks, tip_id, pip_id):

#     return landmarks[tip_id].y < landmarks[pip_id].y


# # ==================================
# # 3. THUMB DETECTION
# # ==================================

# def is_thumb_up(landmarks, handedness):

#     thumb_tip = landmarks[4]
#     thumb_ip = landmarks[3]

#     if handedness == "Right":
#         return thumb_tip.x < thumb_ip.x

#     else:
#         return thumb_tip.x > thumb_ip.x


# # ==================================
# # 4. CORRECT HAND LABEL
# # ==================================

# def get_hand_label(raw_label):

#     # Original webcam frame is NOT mirrored.
#     # MediaPipe handedness assumes mirrored input.
#     # Therefore, swap the labels.

#     if raw_label == "Right":
#         return "Left"

#     return "Right"


# # ==================================
# # 5. OPEN WEBCAM
# # ==================================

# cap = cv2.VideoCapture(0)

# if not cap.isOpened():
#     print("Cannot open webcam")
#     detector.close()
#     exit()

# start_time = time.monotonic()


# # ==================================
# # 6. MAIN LOOP
# # ==================================

# while cap.isOpened():

#     success, frame = cap.read()

#     if not success:
#         print("Cannot read webcam frame")
#         break

#     # Keep original frame for MediaPipe
#     rgb_frame = cv2.cvtColor(
#         frame,
#         cv2.COLOR_BGR2RGB
#     )

#     mp_image = mp.Image(
#         image_format=mp.ImageFormat.SRGB,
#         data=rgb_frame
#     )

#     timestamp = int(
#         (time.monotonic() - start_time) * 1000
#     )

#     # Detect hands
#     result = detector.detect_for_video(
#         mp_image,
#         timestamp
#     )

#     # Mirror display only
#     display_frame = cv2.flip(frame, 1)

#     h, w, _ = display_frame.shape

#     total_fingers = 0

#     # ==================================
#     # 7. PROCESS HANDS
#     # ==================================

#     if result.hand_landmarks:

#         for hand_index, landmarks in enumerate(
#             result.hand_landmarks
#         ):

#             # Original MediaPipe prediction
#             raw_label = (
#                 result.handedness[hand_index][0].category_name
#             )

#             # Correct physical hand label
#             handedness = get_hand_label(raw_label)

#             # Classification confidence
#             confidence = (
#                 result.handedness[hand_index][0].score
#             )

#             print(
#                 f"MediaPipe: {raw_label} | "
#                 f"Corrected: {handedness} | "
#                 f"Confidence: {confidence:.2f}"
#             )

#             finger_count = 0

#             # ==================================
#             # 8. THUMB
#             # ==================================

#             if is_thumb_up(landmarks, handedness):
#                 finger_count += 1

#             # ==================================
#             # 9. OTHER FOUR FINGERS
#             # ==================================

#             fingers = [
#                 (8, 6),
#                 (12, 10),
#                 (16, 14),
#                 (20, 18)
#             ]

#             for tip_id, pip_id in fingers:

#                 if is_finger_up(
#                     landmarks,
#                     tip_id,
#                     pip_id
#                 ):
#                     finger_count += 1

#             total_fingers += finger_count

#             # ==================================
#             # 10. DRAW LANDMARKS
#             # ==================================

#             for point in landmarks:

#                 x = int((1 - point.x) * w)
#                 y = int(point.y * h)

#                 cv2.circle(
#                     display_frame,
#                     (x, y),
#                     5,
#                     (0, 255, 0),
#                     -1
#                 )

#             # ==================================
#             # 11. DISPLAY HAND LABEL
#             # ==================================

#             wrist = landmarks[0]

#             label_x = int((1 - wrist.x) * w)
#             label_y = int(wrist.y * h) - 30

#             cv2.putText(
#                 display_frame,
#                 f"{handedness} Hand: {finger_count}/5",
#                 (max(10, label_x - 80), max(30, label_y)),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.7,
#                 (255, 0, 0),
#                 2
#             )

#     # ==================================
#     # 12. TOTAL FINGER COUNT
#     # ==================================

#     cv2.putText(
#         display_frame,
#         f"Total Fingers: {total_fingers}/10",
#         (30, 50),
#         cv2.FONT_HERSHEY_SIMPLEX,
#         1,
#         (0, 255, 0),
#         3
#     )

#     # ==================================
#     # 13. DISPLAY
#     # ==================================

#     cv2.imshow(
#         "MediaPipe Hand Detection",
#         display_frame
#     )

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break


# # ==================================
# # 14. RELEASE RESOURCES
# # ==================================

# cap.release()
# detector.close()
# cv2.destroyAllWindows()

# print("Finger detection stopped successfully!")
