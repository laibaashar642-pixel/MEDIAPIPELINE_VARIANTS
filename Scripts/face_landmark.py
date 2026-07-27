import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Model path
MODEL_PATH = "../Models/face_landmarker.task"


# Setup model
base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=2
)

face_landmarker = vision.FaceLandmarker.create_from_options(
    options
)


# Camera
cap = cv2.VideoCapture(0)


while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break


    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


    result = face_landmarker.detect(mp_image)


    if result.face_landmarks:

        print(
            "Faces detected:",
            len(result.face_landmarks)
        )


        for face in result.face_landmarks:

            for landmark in face:

                h,w,_ = frame.shape

                x = int(landmark.x*w)
                y = int(landmark.y*h)

                cv2.circle(
                    frame,
                    (x,y),
                    1,
                    (0,255,0),
                    -1
                )


    cv2.imshow(
        "Face Landmarker",
        frame
    )


    if cv2.waitKey(1) & 0xff == 'q':
        break



cap.release()
cv2.destroyAllWindows()