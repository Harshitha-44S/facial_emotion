# Facial Emotion Recognition - Happy vs Sad Classifier

## 📋 Project Overview
This project implements a Convolutional Neural Network (CNN) to classify facial expressions as either **Happy** or **Sad**. The model can perform real-time emotion detection through webcam and classify single images.

---

## 📁 Project Structure
facial_emotion/
│
├── train.py                 # Model training script
├── test.py                  # Single image testing

│
├── dataset/                 # Training data folder
│   ├── happy/               # Happy face images
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── sad/                 # Sad face images
│       ├── img1.jpg
│       ├── img2.jpg
│       └── ...
│
├── models/                  # Saved models
│   ├── my_facial_emotion_model.keras
│  
│
└── screenshots/             # Saved webcam screenshots


---

## 🔧 Installation

### Requirements
```bash
tensorflow>=2.0.0
opencv-python
numpy
matplotlib
pillow
scikit-learn

## Setup
# 1. Clone or create project folder
mkdir facial_emotion
cd facial_emotion

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create dataset folders
mkdir -p dataset/happy dataset/sad models screenshots

## Requirements
tensorflow>=2.0.0
opencv-python>=4.5.0
numpy>=1.19.0
matplotlib>=3.3.0
pillow>=8.0.0
scikit-learn>=0.24.0

Model: Sequential
_________________________________________________________________
Layer (type)                 Output Shape              Param #
=================================================================
Conv2D (32, 3x3)            (None, 128, 128, 32)      896
BatchNormalization          (None, 128, 128, 32)      128
MaxPooling2D (2x2)          (None, 64, 64, 32)        0
Dropout (0.25)              (None, 64, 64, 32)        0
_________________________________________________________________
Conv2D (64, 3x3)            (None, 64, 64, 64)        18496
BatchNormalization          (None, 64, 64, 64)        256
MaxPooling2D (2x2)          (None, 32, 32, 64)        0
Dropout (0.25)              (None, 32, 32, 64)        0
_________________________________________________________________
Conv2D (128, 3x3)           (None, 32, 32, 128)       73856
BatchNormalization          (None, 32, 32, 128)       512
MaxPooling2D (2x2)          (None, 16, 16, 128)       0
Dropout (0.25)              (None, 16, 16, 128)       0
_________________________________________________________________
Flatten                     (None, 32768)             0
Dense (128)                 (None, 128)               4194432
Dropout (0.5)               (None, 128)               0
Dense (1, sigmoid)          (None, 1)                 129
=================================================================
Total params: 4,288,705

