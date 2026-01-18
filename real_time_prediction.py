import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

# === Load trained model ===
model = joblib.load('sign_language_model.pkl')

# === Landmark column names ===
use_z_axis = True  # 🔁 Set False if you want to drop Z for simplicity

if use_z_axis:
    columns = [f'{axis}_{i}' for i in range(21) for axis in ('x', 'y', 'z')]
else:
    columns = [f'{axis}_{i}' for i in range(21) for axis in ('x', 'y')]

# === Webcam setup ===
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("❌ Webcam not found.")
        exit()

# === MediaPipe setup ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# === Prediction smoothing ===
stable_prediction = ""
stable_count = 0
typed_word = ""
cooldown = 0

def save_word_to_file(word):
    if word:
        filename = f"saved_word_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(filename, "w") as file:
            file.write(word)
        print(f"✅ Word saved as '{filename}'")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    current_prediction = ""

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = []
            for pt in hand_landmarks.landmark:
                if use_z_axis:
                    landmarks.extend([pt.x, pt.y, pt.z])
                else:
                    landmarks.extend([pt.x, pt.y])

            if len(landmarks) == len(columns):
                df = pd.DataFrame([landmarks], columns=columns)
                current_prediction = model.predict(df)[0]

    # === Smooth prediction ===
    if current_prediction == stable_prediction:
        stable_count += 1
    else:
        stable_prediction = current_prediction
        stable_count = 0

    if stable_count > 15 and cooldown == 0:
        if len(typed_word) == 0 or typed_word[-1] != stable_prediction:
            typed_word += stable_prediction
            cooldown = 25

    if cooldown > 0:
        cooldown -= 1

    # === UI display ===
    cv2.rectangle(frame, (0, 0), (640, 120), (30, 30, 30), -1)
    cv2.putText(frame, f"📝 Typed Word: {typed_word}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.putText(frame, f"🔤 Current Letter: {stable_prediction or '-'}", (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 180), 2)

    cv2.imshow("🤖 Sign Language Alphabet Recognition", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        typed_word = ""
        stable_prediction = ""
        stable_count = 0
        cooldown = 0
    elif key == ord('s'):
        save_word_to_file(typed_word)
        typed_word = ""

cap.release()
cv2.destroyAllWindows()
