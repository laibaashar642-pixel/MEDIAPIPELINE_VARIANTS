import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Model path
# model_path = "Models/deeplab_v3.tflite"
model_path = "../Models/deeplab_v3.tflite"


# Setup
base_options = python.BaseOptions( # it tells where the model loads
    model_asset_path=model_path
)


options = vision.ImageSegmenterOptions( # AI Instructions
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    output_category_mask=True
)


segmenter = vision.ImageSegmenter.create_from_options(options)


cap = cv2.VideoCapture(0)


while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break


    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    mp_image = mp.Image( #Media pipeline not directly accepts the numpy  image 
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


    result = segmenter.segment(mp_image)


    if result.category_mask:

    # MediaPipe Image -> NumPy array
      mask = result.category_mask.numpy_view()

      mask = np.squeeze(mask)

      mask = np.where(mask > 0, 255, 0).astype(np.uint8)

      mask = cv2.resize(
    mask,
    (frame.shape[1], frame.shape[0]),
    interpolation=cv2.INTER_NEAREST
)

      cv2.imshow("Mask", mask)
#Applying Mask
      output = cv2.bitwise_and( #Bitwise function compares two times like mask is black 255 ,0 
    frame,
    frame,
    mask=mask
)

    #   cv2.imshow("Image Segmenter", output)

      print(mask.min(), mask.max(), np.unique(mask))
      cv2.imshow("Mask", mask)
      cv2.imshow("Image Segmenter", output)

    # key = cv2.waitKey(1) & 0xFF

    # if key == ord('q'):
    #   break
    key = cv2.waitKey(1) & 0xFF
    print(key)

    if key == ord('q'):
     print("Q Pressed")
    break

cap.release()
cv2.destroyAllWindows()


#  hr@techanzy.com
            