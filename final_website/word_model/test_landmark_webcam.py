import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque, Counter

MODEL_PATH = "word_model/signify_landmark_model.keras"
LABEL_PATH = "word_model/landmark_labels.npy"

print("Loading SIGNIFY landmark model...")

model = tf.keras.models.load_model(MODEL_PATH)
labels = np.load(LABEL_PATH, allow_pickle=True)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

sequence = deque(maxlen=30)
prediction_history = deque(maxlen=7)
frame_count = 0

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

try:
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        prediction_text = "Show a sign"
        confidence_text = ""

        while True:
            success, frame = cap.read()

            if not success:
                print("Camera frame not received.")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            features = np.zeros(126, dtype=np.float32)

            if results.multi_hand_landmarks:
                for hand_index, hand_landmarks in enumerate(
                    results.multi_hand_landmarks
                ):
                    slot = hand_index

                    if results.multi_handedness:
                        hand_label = (
                            results.multi_handedness[hand_index]
                            .classification[0].label
                        )
                        slot = 0 if hand_label == "Left" else 1

                    points = np.array([
                        [lm.x, lm.y, lm.z]
                        for lm in hand_landmarks.landmark
                    ], dtype=np.float32)

                    points -= points[0]

                    scale = np.max(
                        np.linalg.norm(points[:, :2], axis=1)
                    )

                    if scale > 0:
                        points /= scale

                    start = slot * 63
                    end = start + 63
                    features[start:end] = points.flatten()

                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

            else:
                prediction_history.clear()
                prediction_text = "Show a sign"

            sequence.append(features)
            frame_count += 1

            if (
                results.multi_hand_landmarks
                and len(sequence) == 30
                and frame_count % 10 == 0
            ):
                input_data = np.array(
                    sequence, dtype=np.float32
                ).reshape(1, 30, 126)

                predictions = model.predict(
                    input_data, verbose=0
                )[0]

                best_index = int(np.argmax(predictions))
                confidence = float(predictions[best_index])

                current_prediction = str(labels[best_index])

                if confidence >= 0.50:
                    prediction_history.append(current_prediction)
                else:
                    prediction_history.append(None)

                valid_predictions = [
                    word for word in prediction_history
                    if word is not None
                ]

                if valid_predictions:
                    most_common_word, count = (
                        Counter(valid_predictions).most_common(1)[0]
                    )

                    if count >= 5:
                        prediction_text = most_common_word
                    else:
                        prediction_text = "Hold sign steady"
                else:
                    prediction_text = "Uncertain"

                confidence_text = (
                    f"Confidence: {confidence * 100:.1f}%"
                )

            cv2.putText(
                frame,
                "SIGNIFY: " + prediction_text,
                (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                confidence_text,
                (15, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Press Q to quit",
                (15, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "SIGNIFY - Live Word Recognition", frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Webcam test closed.")