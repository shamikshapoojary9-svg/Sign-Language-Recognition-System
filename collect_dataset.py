
import cv2
import mediapipe as mp
import csv
import os

# Create dataset folder
os.makedirs("dataset/raw", exist_ok=True)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Enter the sign label
label = input("Enter the sign label (A, B, C, etc.): ").upper()

file_path = "dataset/raw/sign_data.csv"

# Open webcam
cap = cv2.VideoCapture(0)

# Create CSV file
file_exists = os.path.exists(file_path)

with open(file_path, "a", newline="") as file:
    writer = csv.writer(file)

    if not file_exists:
        header = ["label"]
        for i in range(21):
            header.extend([f"x{i}", f"y{i}", f"z{i}"])
        writer.writerow(header)

    print("Press S to save a sample.")
    print("Press Q to quit.")

    while cap.isOpened():
        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                landmarks = []
                for point in hand_landmarks.landmark:
                    landmarks.extend([point.x, point.y, point.z])

                cv2.putText(
                    frame,
                    f"Sign: {label}",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "Press S to save",
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        cv2.imshow("ISL Dataset Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('s') and results.multi_hand_landmarks:
            writer.writerow([label] + landmarks)
            file.flush()
            print(f"Sample saved for {label}")

        elif key == ord('q'):
            break

cap.release()
hands.close()
cv2.destroyAllWindows()
