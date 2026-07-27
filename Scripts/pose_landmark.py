import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = "pose_landmarker_full.task"


# Model setup
base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)


options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    num_poses=1
)


pose_detector = vision.PoseLandmarker.create_from_options(
    options
)


cap = cv2.VideoCapture(0)


while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break


    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


    result = pose_detector.detect(mp_image)


    if result.pose_landmarks:

        print("Pose detected")


        for pose in result.pose_landmarks:

            for landmark in pose:

                h,w,_ = frame.shape

                x = int(landmark.x * w)
                y = int(landmark.y * h)


                cv2.circle(
                    frame,
                    (x,y),
                    5,
                    (0,255,0),
                    -1
                )


    cv2.imshow(
        "Pose Landmarker",
        frame
    )


    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()