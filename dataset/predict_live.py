# pyright: reportAttributeAccessIssue=false
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque


# CONFIG
MODEL_PATH = "models/sign_lstm_model.keras"
LABELS = ["HELLO", "NO", "YES", "HUNGRY", "PLEASE"]
SEQ_LEN = 30
CONF_THRESH = 0.7
SMOOTHING = 7


# LOAD MODEL
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully")


# MEDIAPIPE HAND LANDMARKER (TASKS API)
base_options = python.BaseOptions(
    model_asset_path="models/hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

landmarker = vision.HandLandmarker.create_from_options(options)


# HELPERS
def normalize_landmarks(landmarks):
    wrist = landmarks[0]
    translated = landmarks - wrist
    max_dist = np.max(np.linalg.norm(translated, axis=1))
    return translated / (max_dist + 1e-6)

def draw_prob_bars(frame, probs):
    h, w, _ = frame.shape
    for i, p in enumerate(probs):
        cv2.rectangle(
            frame,
            (20, 100 + i * 35),
            (int(20 + p * 200), 125 + i * 35),
            (0, 255, 0),
            -1,
        )
        cv2.putText(
            frame,
            f"{LABELS[i]}: {p:.2f}",
            (230, 122 + i * 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

# STATE
sequence = deque(maxlen=SEQ_LEN)
pred_history = deque(maxlen=SMOOTHING)


# CAMERA
cap = cv2.VideoCapture(0)
print("🎥 Press Q to quit")


# MAIN LOOP
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = landmarker.detect(mp_image)

    if result.hand_landmarks:
        cv2.putText(
            frame,
            "Hand detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        hand = result.hand_landmarks[0]
        landmarks = np.array([[p.x, p.y, p.z] for p in hand])
        landmarks = normalize_landmarks(landmarks)

        sequence.append(landmarks.flatten())

        if len(sequence) == SEQ_LEN:
            input_data = np.expand_dims(sequence, axis=0)
            probs = model.predict(input_data, verbose=0)[0]

            pred_history.append(probs)
            avg_probs = np.mean(pred_history, axis=0)

            idx = np.argmax(avg_probs)
            confidence = avg_probs[idx]

            if confidence > CONF_THRESH:
                word = LABELS[idx]
                cv2.putText(
                    frame,
                    f"{word} ({confidence:.2f})",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 255, 255),
                    3
                )

            draw_prob_bars(frame, avg_probs)

    else:
        cv2.putText(
            frame,
            "No hand detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )
        sequence.clear()
        pred_history.clear()

    cv2.imshow("AI Sign Language Translator", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
