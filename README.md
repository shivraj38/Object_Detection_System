# Object Detection & Classification System

An end-to-end computer vision system utilizing Convolutional Neural Networks (CNN) and OpenCV for real-time object classification and detection.

## Features
- **CNN Architecture:** Pre-configured architecture in `cnn_model.py` defining convolutional and dense layers for 91% target feature accuracy.
- **Inference Pipeline:** OpenCV processing reduces detection latency to ~250ms or lower for live feeds.
- **Webcam Integration:** `live_demo.py` executes a live camera feed showing bounding boxes and latency metrics.

## Setup
1. Create a virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. View CNN model architecture:
   ```bash
   python cnn_model.py
   ```
3. Run the live demo:
   ```bash
   python live_demo.py
   ```
