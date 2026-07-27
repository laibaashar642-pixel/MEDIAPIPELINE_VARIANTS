# MediaPipe Vision Tasks

A collection of **MediaPipe Vision Task** implementations developed using **Python**, **OpenCV**, and the **MediaPipe Tasks API**. This repository serves as a learning and reference resource for exploring different computer vision tasks provided by MediaPipe.

The implementations demonstrate how to load TensorFlow Lite models, configure MediaPipe task options, perform inference on webcam frames, and visualize the results using OpenCV. Each task is implemented independently to keep the code simple, modular, and easy to understand.

---

# Repository Architecture

This repository follows a modular structure where each script focuses on a single MediaPipe Vision Task. Although the models and outputs differ, every implementation follows the same inference pipeline.

```text
Input Source (Webcam / Image)
            │
            ▼
OpenCV Frame Acquisition
            │
            ▼
Color Space Conversion (BGR → RGB)
            │
            ▼
MediaPipe Image Creation
            │
            ▼
Load TensorFlow Lite Model
            │
            ▼
MediaPipe Task Inference
            │
            ▼
Result Processing
            │
            ▼
Visualization using OpenCV
```

This architecture is common across all implementations, making it easier to understand how different MediaPipe Vision Tasks operate while requiring only task-specific changes during inference and result processing.

---

# Repository Structure

```text
Mediapipeline_Variants/
│
├── Models/
│   ├── hand_landmarker.task
│   ├── face_landmarker.task
│   ├── pose_landmarker.task
│   ├── efficientdet_lite0.tflite
│   └── deeplab_v3.tflite
│
├── Scripts/
│   ├── hand_landmark.py
│   ├── face_detection.py
│   ├── face_landmark.py
│   ├── pose_landmark.py
│   ├── object_detector.py
│   └── image_segmenter.py
│
├── requirements.txt
└── README.md
```
