# Deepfake Detection using AI

This project implements a deepfake detection system using Convolutional Neural Networks (CNN) with transfer learning, built with Python, TensorFlow, OpenCV, and Flask.

## Features

- Video upload and processing
- Frame extraction from videos
- Deepfake detection using a trained CNN model
- Web interface for easy use

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Train the model (optional, if you have a dataset):
   ```
   python train.py --data_dir path/to/dataset
   ```

3. Run the Flask app:
   ```
   python app.py
   ```

4. Open your browser and go to `http://localhost:5000`

## Usage

1. Upload a video file through the web interface.
2. The system will analyze the video and return whether it's real or fake, along with a confidence score.

## Model

The model uses ResNet50 as a base with transfer learning. It classifies images as real or fake. For videos, frames are extracted and the average prediction is used.

## Note

This is a basic implementation. For production use, you would need a larger dataset and more sophisticated training.
