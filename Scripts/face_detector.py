import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Model path
# model_path = "Models/blaze_face_short_range.tflite"
model_path = "../Models/blaze_face_short_range.tflite"


# Setup
base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.FaceDetectorOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE
)

detector = vision.FaceDetector.create_from_options(options)


# Camera
cap = cv2.VideoCapture(0)


while cap.isOpened():

    success, frame = cap.read()

    if not success:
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

    # Detect faces
    result = detector.detect(mp_image)

    # Draw detections
    if result.detections:

        print("Faces detected:", len(result.detections))

        for detection in result.detections:

            bbox = detection.bounding_box

            x = bbox.origin_x
            y = bbox.origin_y
            w = bbox.width
            h = bbox.height

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            score = detection.categories[0].score

            cv2.putText(
                frame,
                f"{score:.2f}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    else:
        print("No Face Detected")

    cv2.imshow(
        "Face Detector",
        frame
    )

    if cv2.waitKey(1) & 0xFF == "q":
        break


cap.release()
cv2.destroyAllWindows()