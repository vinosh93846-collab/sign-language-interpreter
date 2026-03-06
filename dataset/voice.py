import time
import os
import threading
from gtts import gTTS
from playsound import playsound
import pyttsx3

# ---- CONFIG ----
COOLDOWN = 5  # seconds

last_spoken_word = ""
last_spoken_time = 0

engine = pyttsx3.init()

def speak_google(text):
    try:
        filename = "temp_voice.mp3"
        tts = gTTS(text=text, lang="en")
        tts.save(filename)
        playsound(filename)
        os.remove(filename)
    except:
        speak_offline(text)

def speak_offline(text):
    engine.say(text)
    engine.runAndWait()

def speak(text):
    global last_spoken_word, last_spoken_time
    
    current_time = time.time()
    
    # Different word → Speak immediately
    if text != last_spoken_word:
        last_spoken_word = text
        last_spoken_time = current_time
        threading.Thread(target=speak_google, args=(text,), daemon=True).start()
        return
    
    # Same word → Check cooldown
    if current_time - last_spoken_time >= COOLDOWN:
        last_spoken_time = current_time
        threading.Thread(target=speak_google, args=(text,), daemon=True).start()
