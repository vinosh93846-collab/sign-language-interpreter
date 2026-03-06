# collect_data.py
import cv2
import numpy as np
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =========================
# CONFIG
# =========================
DATA_DIR = "dataset/data"
LABELS = ["Hungry", "Please"]
SEQ_LEN = 30
SAMPLES_PER_CLASS = 30  # 10 left + 10 right + 10 variations

os.makedirs(DATA_DIR, exist_ok=True)

# =========================
# NORMALIZATION
# =========================
def normalize_landmarks(landmarks):
    wrist = landmarks[0]
    translated = landmarks - wrist
    max_dist = np.max(np.linalg.norm(translated, axis=1))
    return translated / max_dist

# =========================
# MEDIAPIPE HAND LANDMARKER
# =========================
base_options = python.BaseOptions(
    model_asset_path=os.path.join("models", "hand_landmarker.task")

)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
)

landmarker = vision.HandLandmarker.create_from_options(options)

# =========================
# VIDEO
# =========================
cap = cv2.VideoCapture(0)

for label in LABELS:
    print(f"\nCollecting data for: {label}")
    class_dir = os.path.join(DATA_DIR, label)
    os.makedirs(class_dir, exist_ok=True)

    input("👉 Press ENTER when ready...")

    sample_count = 0

    while sample_count < SAMPLES_PER_CLASS:
        sequence = []

        while len(sequence) < SEQ_LEN:
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            result = landmarker.detect(mp_image)

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                landmarks = np.array([[p.x, p.y, p.z] for p in hand])
                landmarks = normalize_landmarks(landmarks)
                sequence.append(landmarks.flatten())

                cv2.putText(
                    frame,
                    f"{label} | Sample {sample_count+1}",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 255, 0),
                    3
                )

            cv2.imshow("Collecting Data", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                exit()

        np.save(
            os.path.join(class_dir, f"{sample_count}.npy"),
            np.array(sequence)
        )

        sample_count += 1
        print(f"✔ Saved {label} sample {sample_count}")

print("\n✅ DATA COLLECTION COMPLETE")
cap.release()
cv2.destroyAllWindows()
