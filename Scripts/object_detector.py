import cv2
import mediapipe as mp


# MediaPipe imports
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Model path
model_path = "../Models/efficientdet_lite0.tflite"


# Create detector
base_options = python.BaseOptions(
    model_asset_path=model_path
)


options = vision.ObjectDetectorOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    max_results=5,
    score_threshold=0.5
)


detector = vision.ObjectDetector.create_from_options(
    options
)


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


    # Convert to MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # Detection
    result = detector.detect(mp_image)


    # Draw detections
    if result.detections:

        for detection in result.detections:

            bbox = detection.bounding_box

            x = bbox.origin_x
            y = bbox.origin_y

            w = bbox.width
            h = bbox.height


            cv2.rectangle(
                frame,
                (x,y),
                (x+w,y+h),
                (0,255,0),
                2
            )


            category = detection.categories[0]

            label = category.category_name
            score = category.score


            cv2.putText(
                frame,
                f"{label} {score:.2f}",
                (x,y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0,255,0),
                2
            )


            print(
                label,
                score
            )


    else:
        print("No object detected")


    cv2.imshow(
        "Object Detector",
        frame
    )


    if cv2.waitKey(1) & 0xFF == 'q':
        break



cap.release()
cv2.destroyAllWindows()