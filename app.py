# ================== SYSTEM SAFETY (MUST BE FIRST) ==================
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

# ================== IMPORTS ==================
from keras.models import model_from_json
import cv2
import numpy as np
import pyttsx3
import threading
import queue

# ================== LOAD MODEL ==================
with open("signmodel48x48.json", "r") as f:
    model = model_from_json(f.read())

model.load_weights("signmodel48x48.h5")

# ================== LABELS ==================
labels = [
    'A','B','C','D','E','F','G','H','I','J','K','L','M',
    'N','O','P','Q','R','S','T','U','V','W','X','Y','Z','blank'
]

# ================== FEATURE EXTRACTION ==================
def extract_features(img):
    img = img.reshape(1, 48, 48, 1)
    return img / 255.0

# ================== TTS THREAD ==================
speech_queue = queue.Queue()
stop_tts = threading.Event()

def tts_worker():
    engine = pyttsx3.init()
    engine.setProperty("rate", 150)

    while not stop_tts.is_set():
        try:
            text = speech_queue.get(timeout=0.1)
            engine.say(text)
            engine.runAndWait()
        except queue.Empty:
            continue

    engine.stop()

threading.Thread(target=tts_worker, daemon=True).start()

# ================== CAMERA ==================
cap = cv2.VideoCapture(0)

prev_label = None
stable_count = 0
spoken_label = None

STABLE_FRAMES = 5       # lower = faster speech
CONF_THRESHOLD = 0.50   # lower for webcam testing

# ================== MAIN LOOP ==================
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ROI
        cv2.rectangle(frame, (0, 40), (300, 300), (0, 165, 255), 1)
        roi = frame[40:300, 0:300]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (48, 48))
        gray = extract_features(gray)

        # Predict (lightweight call)
        pred = model(gray, training=False).numpy()
        confidence = np.max(pred)
        label = labels[np.argmax(pred)]

        # UI bar
        cv2.rectangle(frame, (0, 0), (300, 40), (0, 165, 255), -1)

        if label != 'blank' and confidence > CONF_THRESHOLD:
            cv2.putText(
                frame,
                f"{label} {confidence*100:.1f}%",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )

            if label == prev_label:
                stable_count += 1
            else:
                stable_count = 1
                prev_label = label

            # 🔊 Speak character ONCE per stable detection
            if stable_count >= STABLE_FRAMES and label != spoken_label:
                print("[INFO] Speaking:", label)
                speech_queue.put(label)
                spoken_label = label

        else:
            prev_label = None
            stable_count = 0
            spoken_label = None

        cv2.imshow("Sign Language Interpreter", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

except KeyboardInterrupt:
    print("[INFO] Interrupted")

finally:
    stop_tts.set()
    cap.release()
    cv2.destroyAllWindows()
