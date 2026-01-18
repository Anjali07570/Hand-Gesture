import cv2
import mediapipe as mp
import csv
import os

# === Setup CSV ===
filename = 'data/gesture_data.csv'
os.makedirs('data', exist_ok=True)

if not os.path.exists(filename):
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        header = [f'{coord}_{i}' for i in range(21) for coord in ('x', 'y', 'z')] + ['label']
        writer.writerow(header)

# === Ask for label once ===
label = input("👉 Enter the label for this gesture (e.g., A, Hello, 1): ")

# === Try opening webcam ===
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Could not open webcam with device 0. Trying device 1...")
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("❌ Still couldn't open webcam. Make sure it's connected and not used elsewhere.")
        exit()

print("✅ Webcam started. Press 's' to save a frame. Press 'q' to quit.")

# === MediaPipe Hands Setup ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Frame not captured. Exiting.")
        break

    frame = cv2.flip(frame, 1)  # Mirror view
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            # Extract landmark data
            data = []
            for lm in handLms.landmark:
                data.extend([lm.x, lm.y, lm.z])

            # Save data if 's' is pressed
            if cv2.waitKey(1) & 0xFF == ord('s'):
                with open(filename, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(data + [label])
                print(f"✅ Frame saved with label: {label}")

    cv2.imshow("🖐️ Collecting Hand Gesture", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("👋 Exiting...")
        break

cap.release()
cv2.destroyAllWindows()
