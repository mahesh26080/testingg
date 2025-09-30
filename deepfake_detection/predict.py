import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import os

def extract_frames(video_path, frame_rate=1):
    cap = cv2.VideoCapture(video_path)
    frames = []
    count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_rate == 0:
            frame = cv2.resize(frame, (224, 224))
            frames.append(frame)
        count += 1
    cap.release()
    return np.array(frames)

def predict_deepfake(video_path, model_path='deepfake_detection_model.h5'):
    model = load_model(model_path)
    frames = extract_frames(video_path)
    if len(frames) == 0:
        return "No frames extracted", 0.0

    predictions = []
    for frame in frames:
        img = img_to_array(frame) / 255.0
        img = np.expand_dims(img, axis=0)
        pred = model.predict(img)
        predictions.append(pred[0])

    avg_pred = np.mean(predictions, axis=0)
    class_idx = np.argmax(avg_pred)
    classes = ['real', 'fake']
    return classes[class_idx], float(avg_pred[class_idx])

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Predict deepfake on video')
    parser.add_argument('--video_path', type=str, required=True, help='Path to video file')
    parser.add_argument('--model_path', type=str, default='deepfake_detection_model.h5')
    args = parser.parse_args()
    result, confidence = predict_deepfake(args.video_path, args.model_path)
    print(f"Prediction: {result}, Confidence: {confidence}")
