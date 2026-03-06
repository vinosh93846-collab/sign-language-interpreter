from tensorflow import keras

model = keras.models.load_model("sign_lstm_model.h5")
model.save("sign_lstm_model.keras")

print("Model converted successfully")
