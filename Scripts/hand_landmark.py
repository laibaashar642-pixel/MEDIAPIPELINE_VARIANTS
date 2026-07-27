# import cv2
# import mediapipe as mp

# from mediapipe.tasks import python
# from mediapipe.tasks.python import vision


# # ==============================
# # Load Model
# # ==============================

# model_path = "hand_landmarker.task"

# base_options = python.BaseOptions(
#     model_asset_path=model_path
# )


# options = vision.HandLandmarkerOptions(
#     base_options=base_options,
#     num_hands=2
# )


# detector = vision.HandLandmarker.create_from_options(
#     options
# )


# # ==============================
# # Camera
# # ==============================

# cap = cv2.VideoCapture(0)


# while cap.isOpened():

#     success, frame = cap.read()

#     if not success:
#         break


#     # OpenCV BGR -> RGB
#     rgb_frame = cv2.cvtColor(
#         frame,
#         cv2.COLOR_BGR2RGB
#     )


#     # Convert to MediaPipe Image
#     mp_image = mp.Image(
#         image_format=mp.ImageFormat.SRGB,
#         data=rgb_frame
#     )


#     # Detect Hand
#     result = detector.detect(mp_image)


#     # Print landmarks
#     if result.hand_landmarks:

#         print(
#             "Hands detected:",
#             len(result.hand_landmarks)
#         )

#         for hand in result.hand_landmarks:

#             for landmark in hand:
#                 print(
#                     landmark.x,
#                     landmark.y,
#                     landmark.z
#                 )


#     # Show camera
#     cv2.imshow(
#         "MediaPipe Hand Landmarker",
#         frame
#     )


#     # Press ESC
#     if cv2.waitKey(1) & 0xFF == 27:
#         break


# cap.release()
# cv2.destroyAllWindows()
import cv2
import mediapipe as mp

# MediaPipe Tasks
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = "../Models/hand_landmarker.task"


# Create model
base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH   #Model pipe ko btana kai file kahan rkhi hui hai
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2
)

detector = vision.HandLandmarker.create_from_options(options)


cap = cv2.VideoCapture(0)


while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break


    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


    result = detector.detect(mp_image)


    if result.hand_landmarks:

        for hand in result.hand_landmarks:

            for landmark in hand:

                h, w, _ = frame.shape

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
        "Hand Landmarker",
        frame
    )


    if cv2.waitKey(1) & 0xFF == 'q':
        break


cap.release()
cv2.destroyAllWindows()