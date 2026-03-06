import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import os



# =====================
# MODEL LOAD
# =====================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sign_lstm_model.keras")

model = tf.keras.models.load_model(MODEL_PATH) # type: ignore

labels = ["HELLO", "NO", "YES", "HUNGRY", "PLEASE"]
SEQ_LEN = 30

# =====================
# MEDIAPIPE SETUP (NEW TASKS API SAFE)
# =====================
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK_MODEL_PATH = os.path.join(BASE_DIR,"models", "hand_landmarker.task")

base_options = python.BaseOptions(
    model_asset_path=TASK_MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

landmarker = vision.HandLandmarker.create_from_options(options)

# =====================
# CAMERA INIT
# =====================
cap = cv2.VideoCapture(0)

sequence = []
latest_result = {
    "prediction": "---",
    "confidence": 0.0,
    "probs": [0] * len(labels)
}


def normalize_landmarks(landmarks):
    wrist = landmarks[0]
    translated = landmarks - wrist
    max_dist = np.max(np.linalg.norm(translated, axis=1))
    if max_dist == 0:
        return translated
    return translated / max_dist


def process_frame():
    global sequence, latest_result

    success, frame = cap.read()
    if not success:
        return None

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = landmarker.detect(mp_image)

    if result.hand_landmarks:
        landmarks = result.hand_landmarks[0]
        lm = np.array([[p.x, p.y, p.z] for p in landmarks])

        lm = normalize_landmarks(lm)
        sequence.append(lm.flatten())

        if len(sequence) > SEQ_LEN:
            sequence.pop(0)

        if len(sequence) == SEQ_LEN:
            input_data = np.expand_dims(sequence, axis=0)
            prediction = model.predict(input_data, verbose=0)[0]

            idx = np.argmax(prediction)
            confidence = float(prediction[idx])

            latest_result["prediction"] = labels[idx]
            latest_result["confidence"] = confidence
            latest_result["probs"] = prediction.tolist()
            #Speak here
            #if confidence > 0.75:
                #speak(latest_result["prediction"])



    else:
        sequence.clear()
        latest_result["prediction"] = "---"
        latest_result["confidence"] = 0.0
        latest_result["probs"] = [0]*len(labels)


    # Overlay text
    cv2.putText(frame,
                f"Prediction: {latest_result['prediction']}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2)

    cv2.putText(frame,
                f"Confidence: {latest_result['confidence']:.2f}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2)

    # Convert to JPEG
    ret, buffer = cv2.imencode('.jpg', frame)
    return buffer.tobytes()
