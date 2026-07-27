import cv2
import mediapipe as mp

# MediaPipe imports
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Model path
model_path = "../Models/gesture_recognizer.task"


# Gesture Recognizer setup
base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.GestureRecognizerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE
)


recognizer = vision.GestureRecognizer.create_from_options(options)


# Camera
cap = cv2.VideoCapture(0)


while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break


    # BGR -> RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # Convert to MediaPipe Image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # Detect gesture
    result = recognizer.recognize(mp_image)


    # Print result
    # Detect gesture



    if result.gestures:

      gesture = result.gestures[0][0]

      print(
        "Gesture:",
        gesture.category_name,
        "Confidence:",
        gesture.score
    )

      cv2.putText(
        frame,
        gesture.category_name,
        (50,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    else:
     print("No gesture detected")

    cv2.putText(
        frame,
        "No Gesture",
        (50,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,0,255),
        2
    )
    cv2.imshow(
        "Gesture Recognizer",
        frame
    )


    if cv2.waitKey(1) & 0xFF == 'q':
        break



cap.release()
cv2.destroyAllWindows()