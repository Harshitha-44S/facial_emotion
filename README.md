# Facial Emotion Recognition - Happy vs Sad Classifier

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Training Results](#training-results)
- [CNN Concepts](#cnn-concepts)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [Resources](#resources)

---

## 📋 Project Overview

This project implements a Convolutional Neural Network (CNN) to classify facial expressions as either **Happy** or **Sad**. The model can perform real-time emotion detection through webcam and classify single images.

---

## 📁 Project Structure

```
facial_emotion/
├── train.py                          # Model training script
├── test.py                           # Single image testing
├── readme.md                         # Documentation
├── my_facial_emotion_model.keras     # Pre-trained model
│
├── Dataset/
│   ├── happy_person_face/           # Happy face images
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── sad_person_face/             # Sad face images
│       ├── img1.jpg
│       ├── img2.jpg
│       └── ...
```

---

## 🔧 Installation

### Requirements

- Python 3.7+
- TensorFlow 2.0+
- OpenCV
- NumPy
- Matplotlib
- Pillow
- Scikit-learn

### Setup

```bash
# 1. Clone or create project folder
mkdir facial_emotion
cd facial_emotion

# 2. Install dependencies
pip install tensorflow>=2.0.0 opencv-python>=4.5.0 numpy>=1.19.0 matplotlib>=3.3.0 pillow>=8.0.0 scikit-learn>=0.24.0

# 3. Create dataset folders
mkdir -p Dataset/happy_person_face Dataset/sad_person_face
```

---

## 🚀 Usage

### Training the Model

```bash
python train.py
```

### Testing on Single Image

```bash
python test.py
```

### Real-time Webcam Detection

The model performs emotion detection in real-time with visual indicators:
- **Green box** = Happy emotion
- **Red box** = Sad emotion

---

## 🧠 Model Architecture

### CNN Model (Custom)

```
Sequential Model
_________________________________________________________________
Layer (type)                 Output Shape              Param #
=================================================================
Conv2D (32, 3x3)             (None, 128, 128, 32)      896
BatchNormalization           (None, 128, 128, 32)      128
MaxPooling2D (2x2)           (None, 64, 64, 32)        0
Dropout (0.25)               (None, 64, 64, 32)        0
_________________________________________________________________
Conv2D (64, 3x3)             (None, 64, 64, 64)        18496
BatchNormalization           (None, 64, 64, 64)        256
MaxPooling2D (2x2)           (None, 32, 32, 64)        0
Dropout (0.25)               (None, 32, 32, 64)        0
_________________________________________________________________
Conv2D (128, 3x3)            (None, 32, 32, 128)       73856
BatchNormalization           (None, 32, 32, 128)       512
MaxPooling2D (2x2)           (None, 16, 16, 128)       0
Dropout (0.25)               (None, 16, 16, 128)       0
_________________________________________________________________
Flatten                      (None, 32768)             0
Dense (128)                  (None, 128)               4194432
Dropout (0.5)                (None, 128)               0
Dense (1, sigmoid)           (None, 1)                 129
=================================================================
Total params: 4,288,705
```

### Transfer Learning Model (MobileNetV2)

```
Sequential Model with MobileNetV2
_________________________________________________________________
Layer (type)                 Output Shape              Param #
=================================================================
MobileNetV2 (pretrained)     (None, 4, 4, 1280)        2,257,984
GlobalAveragePooling2D       (None, 1280)              0
Dropout (0.3)                (None, 1280)              0
Dense (128)                  (None, 128)               163,968
Dropout (0.3)                (None, 128)               0
Dense (1, sigmoid)           (None, 1)                 129
=================================================================
Total params: 2,422,081
```

---

## 📈 Training Results

| Metric | Value |
|--------|-------|
| Training Accuracy | ~95% |
| Validation Accuracy | ~90% |
| Loss Function | Binary Crossentropy |
| Optimizer | Adam (lr=0.001) |
| Batch Size | 32 |
| Image Size | 128x128 |
| Epochs | 30 |
| Dropout Rate | 0.3 - 0.5 |

---

## 🧠 CNN Concepts

### 1. Convolutional Layers
Extracts features from images using filters:

```python
Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3))
```

### 2. Pooling Layers
Reduces spatial dimensions to avoid overfitting:

```python
MaxPooling2D(2,2)
```

### 3. Batch Normalization
Normalizes layer inputs to stabilize and accelerate training:

```python
BatchNormalization()
```

### 4. Dropout Regularization
Prevents overfitting by randomly dropping neurons during training:

```python
Dropout(0.5)  # Randomly drops 50% of neurons
```

### 5. Data Augmentation
Creates varied training data to improve generalization:

```python
ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    width_shift_range=0.1
---

## 🔍 Troubleshooting

### Model Won't Load

Check if model file exists:
```bash
ls -la my_facial_emotion_model.keras
```

Debug model architecture:
```python
import tensorflow as tf
model = tf.keras.models.load_model('my_facial_emotion_model.keras')
model.summary()
```

### Webcam Not Working

- Check webcam connection
- Close other camera applications
- Run as administrator
- Try different USB port
- Check camera permissions (on Linux/Mac)

### Poor Accuracy

- Add more training images (at least 1000 per class)
- Adjust learning rate
- Increase number of epochs
- Try different architecture
- Use aggressive data augmentation
- Balance your dataset (equal samples per class)

---

## 📸 Sample Output

When running webcam detection:

```
🎭 FACIAL EMOTION RECOGNITION - WEBCAM
====================================
✅ Model loaded successfully!
📷 Webcam opened: 640x480 at 30.0 FPS

🎯 INSTRUCTIONS:
  - Look at the camera
  - Green box = HAPPY 😄
  - Red box = SAD 😢
  - Press 'q' to quit
  - Press 's' to save screenshot
====================================
```

---

## 🤝 Contributing

Feel free to fork this project and improve it:

- [ ] Add more emotions (angry, surprised, neutral)
- [ ] Improve accuracy with ensemble methods
- [ ] Add video file processing
- [ ] Create mobile app version
- [ ] Add emotion tracking over time
- [ ] Deploy as web application
- [ ] Add model interpretability features
- [ ] Implement real-time performance metrics

---

## 📚 Resources

- [TensorFlow Documentation](https://www.tensorflow.org/)
- [CNN Explained - YouTube](https://www.youtube.com/results?search_query=cnn+explained)
- [Transfer Learning Guide](https://www.tensorflow.org/tutorials/images/transfer_learning)
- [OpenCV Tutorials](https://docs.opencv.org/master/d9/df8/tutorial_root.html)
- [Keras API Reference](https://keras.io/api/)

---

## 📝 License

This project is open source and available for educational purposes.

---

**Last Updated:** February 2026
