# Sample Dataset Structure for Deepfake Detection Training

This directory should contain two subdirectories:

- `real/` : Contains real (non-manipulated) face images extracted from videos.
- `fake/` : Contains manipulated or deepfake face images.

Each subdirectory should have images in JPG or PNG format.

Example structure:

```
sample_dataset/
├── real/
│   ├── real1.jpg
│   ├── real2.jpg
│   └── ...
└── fake/
    ├── fake1.jpg
    ├── fake2.jpg
    └── ...
```

You can create your own dataset by extracting frames from real and fake videos and saving them into these folders.

## Training Instructions

1. Place your dataset in the `sample_dataset` directory following the above structure.
2. Run the training script:

```bash
python train.py --data_dir sample_dataset --epochs 10 --batch_size 32
```

3. The trained model will be saved as `deepfake_detection_model.h5` in the project root.
4. Use this model to run the Flask app and perform detection.
