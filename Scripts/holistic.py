import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Model path
model_path = "../Models/holistic_landmarker.task"


# Setup model
base_options = python.BaseOptions(
    model_asset_path=model_path
)


options = vision.HolisticLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE
)


holistic = vision.HolisticLandmarker.create_from_options(
    options
)


# Camera
cap = cv2.VideoCapture(0)


while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break


    # BGR -> RGB
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # MediaPipe Image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


    # Detect
    result = holistic.detect(mp_image)


    # Print landmarks count

    if result.pose_landmarks:
        print(
            "Pose detected"
        )


    if result.face_landmarks:
        print(
            "Face detected"
        )


    if result.left_hand_landmarks:
        print(
            "Left hand detected"
        )


    if result.right_hand_landmarks:
        print(
            "Right hand detected"
        )


    cv2.imshow(
        "Holistic Landmarker",
        frame
    )


    if cv2.waitKey(1) & 0xFF == 'q':
        break



cap.release()
cv2.destroyAllWindows()