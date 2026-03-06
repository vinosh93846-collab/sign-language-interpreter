import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# ======================
# CONFIG
# ======================
DATA_DIR = "dataset/data"
SIGNS = ["HELLO", "NO", "YES","HUNGRY","PLEASE"]
SEQ_LEN = 30

# ======================
# LOAD DATA
# ======================
X, y = [], []

for idx, sign in enumerate(SIGNS):
    folder = os.path.join(DATA_DIR, sign)
    for file in os.listdir(folder):
        if not file.endswith(".npy"):
            continue  # ❌ skip mp4, txt, etc.

        data = np.load(
            os.path.join(folder, file),
            allow_pickle=True
    )
    

        X.append(data)
        y.append(idx)

X = np.array(X)
y = to_categorical(y)

print("X shape:", X.shape)
print("y shape:", y.shape)

# ======================
# SPLIT
# ======================
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

# ======================
# MODEL
# ======================
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(SEQ_LEN, 63)),
    LSTM(64),
    Dropout(0.4),
    Dense(32, activation="relu"),
    Dense(len(SIGNS), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ======================
# TRAIN
# ======================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=16,
    callbacks=[early_stop]
)

# ======================
# SAVE
# ======================
model.save("sign_lstm_model.keras")
print("✅ Model saved successfully")
