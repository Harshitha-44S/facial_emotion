import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import os
import time

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

print("="*60)
print("🎭 FACIAL EMOTION RECOGNITION - WEBCAM")
print("="*60)

# ============================================
# Load your trained model
# ============================================
def load_emotion_model():
    """Load the trained emotion recognition model"""
    
    # Create model architecture (matching your trained model)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(128, 128, 3),
        include_top=False,
        weights=None
    )
    
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])
    
    # Load weights
    model.build((None, 128, 128, 3))
    
    if os.path.exists("my_facial_emotion_model.keras"):
        model.load_weights("my_facial_emotion_model.keras", skip_mismatch=True)
        print("✅ Model loaded successfully!")
    else:
        print("❌ Model file not found!")
        print("Please ensure 'my_facial_emotion_model.keras' is in the current folder")
        exit()
    
    return model

# ============================================
# Emotion Prediction Function
# ============================================
def predict_emotion(face_img, model):
    """Predict emotion from face image"""
    
    # Resize to model input size
    face_resized = cv2.resize(face_img, (128, 128))
    
    # Convert BGR to RGB
    face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
    
    # Normalize for MobileNetV2 (values between -1 and 1)
    face_normalized = (face_rgb.astype(np.float32) / 127.5) - 1.0
    
    # Add batch dimension
    face_batch = np.expand_dims(face_normalized, axis=0)
    
    # Predict
    prediction = model.predict(face_batch, verbose=0)[0][0]
    
    # Interpret result
    if prediction > 0.5:
        emotion = "SAD"
        confidence = prediction
        color = (0, 0, 255)  # Red for sad
    else:
        emotion = "HAPPY"
        confidence = 1 - prediction
        color = (0, 255, 0)  # Green for happy
    
    return emotion, confidence, color

# ============================================
# Main Webcam Function
# ============================================
def run_webcam():
    """Run webcam with real-time emotion detection"""
    
    # Load the model
    model = load_emotion_model()
    
    # Load face detector
    print("\n📷 Initializing face detector...")
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    # Initialize webcam
    print("🔌 Opening webcam...")
    cap = cv2.VideoCapture(0)
    
    # Check if webcam opened successfully
    if not cap.isOpened():
        print("❌ ERROR: Could not open webcam!")
        print("Please check:")
        print("  - Webcam is connected")
        print("  - No other app is using the webcam")
        print("  - You have given camera permissions")
        return
    
    # Get webcam properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"✅ Webcam opened: {width}x{height} at {fps:.1f} FPS")
    print("\n🎯 INSTRUCTIONS:")
    print("  - Look at the camera")
    print("  - Green box = HAPPY 😄")
    print("  - Red box = SAD 😢")
    print("  - Press 'q' to quit")
    print("  - Press 's' to save screenshot")
    print("-"*60)
    
    # For FPS calculation
    fps_counter = 0
    fps_start_time = time.time()
    display_fps = 0
    
    # Main loop
    while True:
        # Read frame from webcam
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Failed to grab frame")
            break
        
        # Make a copy for display
        display_frame = frame.copy()
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100)  # Minimum face size
        )
        
        # Process each detected face
        for (x, y, w, h) in faces:
            # Extract face region
            face_roi = frame[y:y+h, x:x+w]
            
            # Predict emotion
            emotion, confidence, color = predict_emotion(face_roi, model)
            
            # Draw rectangle around face
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 3)
            
            # Prepare label text
            label = f"{emotion} ({confidence*100:.1f}%)"
            
            # Calculate text size for background
            (label_width, label_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
            )
            
            # Draw background for text
            cv2.rectangle(
                display_frame,
                (x, y - label_height - 15),
                (x + label_width + 10, y - 5),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                display_frame,
                label,
                (x + 5, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),  # White text
                2
            )
            
            # Add emoji indicator
            emoji = "😄" if emotion == "HAPPY" else "😢"
            cv2.putText(
                display_frame,
                emoji,
                (x + w - 40, y + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                color,
                3
            )
        
        # Calculate and display FPS
        fps_counter += 1
        if time.time() - fps_start_time >= 1.0:
            display_fps = fps_counter
            fps_counter = 0
            fps_start_time = time.time()
        
        # Draw FPS and instructions
        cv2.putText(
            display_frame,
            f"FPS: {display_fps}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )
        
        cv2.putText(
            display_frame,
            "Press 'q' to quit | 's' to save",
            (10, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1
        )
        
        # Count faces detected
        face_count = len(faces)
        if face_count == 0:
            cv2.putText(
                display_frame,
                "No face detected",
                (width//2 - 100, height//2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )
        
        # Show the frame
        cv2.imshow('Facial Emotion Recognition - Happy vs Sad', display_frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n👋 Quitting...")
            break
        elif key == ord('s'):
            # Save screenshot
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"emotion_{timestamp}.jpg"
            cv2.imwrite(filename, display_frame)
            print(f"📸 Screenshot saved: {filename}")
    
    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Webcam closed")

# ============================================
# Run the webcam
# ============================================
if __name__ == "__main__":
    try:
        run_webcam()
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nTroubleshooting tips:")
        print("1. Make sure your webcam is connected")
        print("2. Close other apps using camera")
        print("3. Run as administrator if needed")
        print("4. Check if 'my_facial_emotion_model.keras' exists")